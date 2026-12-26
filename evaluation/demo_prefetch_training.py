"""Execute a tiny real training loop with depth-0/depth-1/depth-2 CPU prefetch.

This is an integration example, not a replacement for ``training/train.py``.
It uses the production ``EpochPlan``, ``materialize_group``, ``train.update``,
``train.collate`` and ``variable.packed_collate`` paths.  The default compares
the selected depth against depth zero and fails if sample order, losses, or
final weights differ.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from types import SimpleNamespace

from training.prefetch import PrefetchRequest, Prefetcher


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depth', type=int, choices=(0, 1, 2), default=2)
    p.add_argument('--layout', choices=('padded', 'packed'), default='packed')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--samples', type=int, default=24)
    p.add_argument('--token-budget', type=int, default=48)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-bytes', type=int, default=8 << 20)
    return p


def make_rows(count):
    from training.train import Example

    rows = []
    for index in range(count):
        prompt_length = 3 + index % 7
        target_length = 2 + index % 5
        prompt = [1 + (index * 17 + offset) % 127 for offset in range(prompt_length)]
        target = [1 + (index * 31 + offset) % 127 for offset in range(target_length)]
        example = Example(prompt, target)
        example.sample_id = f'sample-{index}'
        rows.append(example)
    return rows


def make_plan(rows, args, epoch):
    from training.token_batching import build_epoch_plan, policy_from_args

    policy = policy_from_args(SimpleNamespace(
        packing='bfd' if args.layout == 'packed' else 'off',
        token_budget=args.token_budget,
        token_budget_scope='rank',
        packing_shuffle=True,
        seed=args.seed,
        gradient_accumulation=1,
    ), world=1)
    return build_epoch_plan(rows, policy, world=1, epoch=epoch)


def make_requests(plan, epoch):
    requests = []
    for group in range(len(plan)):
        batches = plan.rank_bins(group, 0)
        indices = tuple(index for batch in batches for index in batch)
        # Conservative upper bound for one fetch's temporary Python/tensor
        # working set.  Integration code should derive this from its reader.
        reserve = sum(plan.bin_tokens(batch) for batch in batches) * 256 + 8192
        requests.append(PrefetchRequest(
            epoch=epoch,
            group=group,
            rank=0,
            indices=indices,
            batches=tuple(batches),
            fallback_indices=plan.bins[0] if not batches else (),
            reserve_bytes=reserve,
        ))
    return tuple(requests)


def fetch_group(plan, rows):
    from training.token_batching import materialize_group

    def fetch(request):
        # Only this rank's bins are read.  No cursor, RNG, optimizer, or
        # distributed collective is touched in the worker.
        return materialize_group(plan, rows, request.group, request.rank)

    return fetch


def make_model(torch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(128, 24)
            self.projection = torch.nn.Linear(24, 128)

        def forward(self, input_ids, logits_to_keep, **_kwargs):
            hidden = self.embedding(input_ids)
            if logits_to_keep.ndim == 1:
                selected = hidden.reshape(-1, hidden.shape[-1])[logits_to_keep]
                logits = self.projection(selected).unsqueeze(0)
            else:
                index = logits_to_keep.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
                selected = torch.gather(hidden, 1, index)
                logits = self.projection(selected)
            return SimpleNamespace(logits=logits)

    return Model()


class NoScale:
    """Minimal GradScaler contract for an unambiguously FP32 CPU demo."""

    def scale(self, loss):
        return loss

    def unscale_(self, _optimizer):
        pass

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass

    def is_enabled(self):
        return False

    def get_scale(self):
        return 1.0


def weight_digest(model, torch):
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def run(args, depth, torch):
    from training import train

    rows = make_rows(args.samples)
    torch.manual_seed(args.seed)
    model = make_model(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = NoScale()
    device = torch.device('cpu')
    losses, order, stats = [], [], []

    for epoch in range(args.epochs):
        plan = make_plan(rows, args, epoch)
        requests = make_requests(plan, epoch)
        # One prefetcher per epoch keeps request metadata bounded and makes
        # cross-epoch discard/resume behavior explicit.
        with Prefetcher(requests, fetch_group(plan, rows), depth=depth,
                        max_bytes=args.max_bytes) as prefetcher:
            for item in prefetcher:
                order.extend(item.request.indices)
                loss, _norm = train.update(
                    model, optimizer, scaler, item.value, 1, 0, device)
                losses.append(loss)
        stats.append(prefetcher.stats())

    return dict(
        depth=depth,
        layout=args.layout,
        sample_order=order,
        losses=losses,
        final_weight_sha256=weight_digest(model, torch),
        stats=[asdict(item) for item in stats],
    )


def main(argv=None):
    args = parser().parse_args(argv)
    if args.epochs < 1 or args.samples < 4 or args.token_budget < 1 or args.max_bytes < 1:
        parser().error('epochs/samples/token-budget/max-bytes must be positive; samples >= 4')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    baseline = run(args, 0, torch)
    selected = baseline if args.depth == 0 else run(args, args.depth, torch)
    equivalent = (
        selected['sample_order'] == baseline['sample_order']
        and selected['losses'] == baseline['losses']
        and selected['final_weight_sha256'] == baseline['final_weight_sha256']
    )
    if not equivalent:
        raise RuntimeError('prefetch changed sample order, losses, or final weights')
    print(json.dumps(dict(
        equivalent_to_depth0=equivalent,
        baseline=baseline,
        selected=selected,
    ), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

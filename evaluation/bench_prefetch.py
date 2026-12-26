"""Re-runnable synchronous versus CPU-prefetch A/B benchmark.

The default workload is deliberately small and single-threaded.  It separates
artificial slow reads (``--source synthetic --read-delay-ms``) from real mmap
reads (``--source mmap``), reports wait/step p50/p95, end-to-end supervised
tokens/s, peak RSS, prefetch byte accounting, pinned bytes, and queue watermarks.
GPU prefetch is not implemented here; extra VRAM is therefore reported as zero
with an explicit reason rather than estimated.
"""
from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import platform
import random
import resource
import sys
import tempfile
import threading
from time import perf_counter, sleep
from types import SimpleNamespace

from training.prefetch import PrefetchRequest, Prefetcher


@dataclass(frozen=True)
class PreparedBatch:
    inputs: dict
    labels: object
    supervised_tokens: int
    sample_ids: tuple[str, ...]


class SyntheticRows:
    """Deterministic Python rows with optional per-sample artificial latency."""

    def __init__(self, specs, *, read_delay_ms=0.0):
        self.specs = tuple(specs)
        self.read_delay_seconds = read_delay_ms / 1000.0

    def __len__(self):
        return len(self.specs)

    def example_lengths(self):
        return tuple(len(prompt) + len(target) for prompt, target in self.specs)

    def supervised_lengths(self):
        return tuple(len(target) for _prompt, target in self.specs)

    def __getitem__(self, index):
        from training.train import Example

        if self.read_delay_seconds:
            sleep(self.read_delay_seconds)
        prompt, target = self.specs[index]
        example = Example(list(prompt), list(target))
        example.sample_id = f'sample-{index}'
        return example


class MmapRows:
    """Read-only u32 mmap rows with no shared file cursor."""

    def __init__(self, path, specs):
        self.specs = tuple(specs)
        self._stream = Path(path).open('rb')
        self._data = mmap.mmap(self._stream.fileno(), 0, access=mmap.ACCESS_READ)
        self._offsets = [0]
        for prompt, target in self.specs:
            self._offsets.append(self._offsets[-1] + len(prompt) + len(target))

    @classmethod
    def write(cls, path, specs):
        if array('I').itemsize != 4:
            raise RuntimeError('mmap benchmark requires 32-bit unsigned int')
        with Path(path).open('wb') as stream:
            for prompt, target in specs:
                values = array('I', (*prompt, *target))
                if sys.byteorder != 'little':
                    values.byteswap()
                values.tofile(stream)

    def __len__(self):
        return len(self.specs)

    def example_lengths(self):
        return tuple(len(prompt) + len(target) for prompt, target in self.specs)

    def supervised_lengths(self):
        return tuple(len(target) for _prompt, target in self.specs)

    def __getitem__(self, index):
        from training.train import Example

        start = self._offsets[index] * 4
        stop = self._offsets[index + 1] * 4
        values = array('I')
        values.frombytes(self._data[start:stop])
        if sys.byteorder != 'little':
            values.byteswap()
        tokens = values.tolist()
        prompt, _target = self.specs[index]
        example = Example(tokens[:len(prompt)], tokens[len(prompt):])
        example.sample_id = f'sample-{index}'
        return example

    def close(self):
        self._data.close()
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('expected a non-negative integer')
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('expected a finite non-negative number')
    return number


def parser():
    p = argparse.ArgumentParser(prog='kai bench-prefetch', description=__doc__)
    p.add_argument('--source', choices=('synthetic', 'mmap', 'both'), default='synthetic')
    p.add_argument('--layout', choices=('fixed', 'padded', 'packed', 'all'), default='all')
    p.add_argument('--depths', type=positive, nargs='+', default=[0, 1, 2],
                   help='must include 0 for the synchronous baseline')
    p.add_argument('--steps', type=positive, default=24)
    p.add_argument('--warmup', type=nonnegative, default=3)
    p.add_argument('--samples', type=positive, default=128)
    p.add_argument('--length', type=positive, default=192)
    p.add_argument('--prompt-length', type=positive,
                   help='SFT prompt length (default: half of --length)')
    p.add_argument('--kind', choices=('cpt', 'sft'), default='sft')
    p.add_argument('--batch-size', type=positive, default=4)
    p.add_argument('--gradient-accumulation', type=positive, default=1)
    p.add_argument('--token-budget', type=positive, default=256)
    p.add_argument('--packing-shuffle', action='store_true', default=True)
    p.add_argument('--no-packing-shuffle', dest='packing_shuffle', action='store_false')
    p.add_argument('--read-delay-ms', type=nonnegative_float, default=1.0,
                   help='artificial per-sample delay for synthetic rows only')
    p.add_argument('--max-bytes', type=positive, default=64 << 20)
    p.add_argument('--bytes-per-token', type=positive, default=256,
                   help='conservative in-flight reservation per decoder token')
    p.add_argument('--hidden', type=positive, default=32)
    p.add_argument('--vocab', type=positive, default=257)
    p.add_argument('--seed', type=nonnegative, default=42)
    p.add_argument('--cpu-threads', type=positive, default=1)
    p.add_argument('--json', type=Path, metavar='FILE',
                   help='also write the full report as JSON')
    return p


def parse_args(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.length < 4:
        p.error('--length must be at least four')
    if 0 not in args.depths:
        p.error('--depths must include 0 for the synchronous baseline')
    args.depths = sorted(set(args.depths))
    if args.vocab < 3:
        p.error('--vocab must be at least three')
    prompt = args.prompt_length or max(1, args.length // 2)
    if args.kind == 'sft' and prompt > args.length - 2:
        p.error('--prompt-length must leave at least two target tokens')
    args.prompt_length = 1 if args.kind == 'cpt' else prompt
    return args


def make_specs(args):
    rng = random.Random(args.seed)
    specs = []
    for index in range(args.samples):
        length = max(4, args.length + (index % 5) - 2)
        prompt_length = 1 if args.kind == 'cpt' else min(args.prompt_length, length - 2)
        tokens = [rng.randrange(1, args.vocab) for _ in range(length)]
        specs.append((tuple(tokens[:prompt_length]), tuple(tokens[prompt_length:])))
    return tuple(specs)


def prepare_examples(examples, torch):
    from training import train

    inputs, labels = train.collate(examples, 0, torch.device('cpu'))
    return PreparedBatch(inputs, labels, sum(len(example.target) for example in examples),
                         tuple(example.sample_id for example in examples))


def prepare_packed(batch, torch):
    from training.variable import packed_collate

    inputs, labels = packed_collate(batch, 0, torch.device('cpu'))
    return PreparedBatch(inputs, labels, batch.supervised_tokens, batch.sample_ids)


def reserve_bytes(indices, lengths, batch_count, args):
    tokens = sum(lengths[index] for index in indices)
    return tokens * args.bytes_per_token + max(1, batch_count) * 8192


def fixed_workload(rows, args, total):
    from training.token_batching import decoder_lengths

    lengths = decoder_lengths(rows)
    group_size = args.batch_size * args.gradient_accumulation
    if len(rows) < total * group_size:
        raise ValueError('--samples is too small for --steps, warmup, batch size, and accumulation')
    order = list(range(len(rows)))
    random.Random(args.seed + 101).shuffle(order)
    requests = []
    for step in range(total):
        chunk = order[step * group_size:(step + 1) * group_size]
        batches = tuple(tuple(chunk[start:start + args.batch_size])
                        for start in range(0, len(chunk), args.batch_size))
        indices = tuple(index for batch in batches for index in batch)
        requests.append(PrefetchRequest(
            0, step, 0, indices, batches,
            reserve_bytes=reserve_bytes(indices, lengths, len(batches), args)))

    def fetch(item):
        import torch

        return [prepare_examples([rows[index] for index in batch], torch)
                for batch in item.batches]

    return tuple(requests), fetch


def planned_workload(rows, args, total, *, packing):
    from training import token_batching

    lengths = token_batching.decoder_lengths(rows)
    policy = token_batching.policy_from_args(SimpleNamespace(
        packing='bfd' if packing else 'off', token_budget=args.token_budget,
        token_budget_scope='rank', packing_shuffle=args.packing_shuffle,
        seed=args.seed, gradient_accumulation=args.gradient_accumulation), world=1)
    plans = {}
    requests = []
    epoch = 0
    while len(requests) < total:
        plan = token_batching.build_epoch_plan(rows, policy, world=1, epoch=epoch)
        plans[epoch] = plan
        for group in range(len(plan)):
            batches = plan.rank_bins(group, 0)
            indices = tuple(index for batch in batches for index in batch)
            requests.append(PrefetchRequest(
                epoch, group, 0, indices, tuple(batches),
                reserve_bytes=reserve_bytes(indices, lengths, len(batches), args)))
            if len(requests) == total:
                break
        epoch += 1

    def fetch(item):
        import torch
        from training.token_batching import materialize_group

        plan = plans[item.epoch]
        batches = materialize_group(plan, rows, item.group, item.rank)
        if packing:
            return [prepare_packed(batch, torch) for batch in batches]
        return [prepare_examples(batch, torch) for batch in batches]

    return tuple(requests), fetch


class TinyModel:
    def __new__(cls, torch, *, vocab, hidden):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(vocab, hidden)
                self.projection = torch.nn.Linear(hidden, vocab)

            def forward(self, input_ids, logits_to_keep, **_kwargs):
                embedded = self.embedding(input_ids)
                if logits_to_keep.ndim == 1:
                    selected = embedded.reshape(-1, embedded.shape[-1])[logits_to_keep]
                else:
                    index = logits_to_keep.unsqueeze(-1).expand(
                        -1, -1, embedded.shape[-1])
                    selected = torch.gather(embedded, 1, index).reshape(
                        -1, embedded.shape[-1])
                return self.projection(selected)

        return Model()


def consume(model, optimizer, prepared, torch):
    import torch.nn.functional as F

    count = sum(batch.supervised_tokens for batch in prepared)
    if count <= 0:
        raise ValueError('benchmark request has no supervised tokens')
    optimizer.zero_grad(set_to_none=True)
    total = None
    for batch in prepared:
        logits = model(**batch.inputs)
        labels = batch.labels
        loss_mask = batch.inputs.get('loss_mask')
        if loss_mask is not None:
            mask = loss_mask.reshape(-1)
            logits = logits.reshape(-1, logits.shape[-1])[mask]
            labels = labels.reshape(-1)[mask]
        value = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                reduction='sum')
        total = value if total is None else total + value
    loss = total / count
    loss.backward()
    optimizer.step()
    return loss.item(), count


def current_rss_bytes():
    try:
        pages = int(Path('/proc/self/statm').read_text().split()[1])
        return pages * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError, IndexError):
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage * (1024 if sys.platform != 'darwin' else 1)


class PeakRSS:
    def __init__(self, interval=0.005):
        self.interval = interval
        self.baseline = 0
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        self.peak = max(self.peak, current_rss_bytes())
        while not self._stop.wait(self.interval):
            self.peak = max(self.peak, current_rss_bytes())

    def __enter__(self):
        self.baseline = current_rss_bytes()
        self.peak = self.baseline
        self._thread = threading.Thread(target=self._sample, name='kai-prefetch-rss')
        self._thread.start()
        return self

    def __exit__(self, *_args):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, current_rss_bytes())


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(fraction * len(ordered)) - 1]


def weight_digest(model, torch):
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def stats_record(stats):
    return {name: getattr(stats, name) for name in stats.__dataclass_fields__}


def run_depth(args, depth, requests, fetch):
    import torch

    gc.collect()
    torch.manual_seed(args.seed)
    model = TinyModel(torch, vocab=args.vocab, hidden=args.hidden)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    model.train()
    total_steps = args.warmup + args.steps
    wait_ms, step_ms, losses = [], [], []
    measured_tokens = 0
    with PeakRSS() as rss:
        with Prefetcher(requests, fetch, depth=depth, max_bytes=args.max_bytes) as prefetcher:
            iterator = iter(prefetcher)
            for index in range(total_steps):
                started = perf_counter()
                item = next(iterator)
                loss, tokens = consume(model, optimizer, item.value, torch)
                elapsed = perf_counter() - started
                if index >= args.warmup:
                    wait_ms.append(item.wait_seconds * 1000.0)
                    step_ms.append(elapsed * 1000.0)
                    losses.append(loss)
                    measured_tokens += tokens
            stats = prefetcher.stats()
    leaked = [thread.name for thread in threading.enumerate()
              if thread.name.startswith('kai-prefetch-')]
    if leaked:
        raise RuntimeError(f'prefetch threads remained after close: {leaked}')
    elapsed_seconds = sum(step_ms) / 1000.0
    return dict(
        depth=depth,
        measured_steps=args.steps,
        supervised_tokens=measured_tokens,
        wait_ms_p50=percentile(wait_ms, 0.50),
        wait_ms_p95=percentile(wait_ms, 0.95),
        step_ms_p50=percentile(step_ms, 0.50),
        step_ms_p95=percentile(step_ms, 0.95),
        end_to_end_supervised_tokens_per_second=measured_tokens / elapsed_seconds,
        peak_rss_bytes=rss.peak,
        rss_delta_bytes=max(0, rss.peak - rss.baseline),
        pinned_bytes=stats.peak_pinned_bytes,
        extra_vram_bytes=0,
        gpu_prefetch='not implemented; CPU-only benchmark',
        queue=dict(max_depth=stats.max_queue_depth,
                   peak_outstanding=stats.peak_outstanding,
                   final_depth=stats.queued),
        prefetch=stats_record(stats),
        losses=losses,
        final_weight_sha256=weight_digest(model, torch),
        prefetch_threads_after_close=leaked,
    )


def limit_threads(count):
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(count)
    import torch

    torch.set_num_threads(count)
    try:
        torch.set_num_interop_threads(count)
    except RuntimeError:
        pass


def run(args):
    limit_threads(args.cpu_threads)
    import numpy
    import torch

    specs = make_specs(args)
    layouts = ('fixed', 'padded', 'packed') if args.layout == 'all' else (args.layout,)
    sources = ('synthetic', 'mmap') if args.source == 'both' else (args.source,)
    report = dict(
        schema_version=1,
        workload='CPU data fetch + collate + tiny optimizer update; single thread',
        environment=dict(python=sys.version.split()[0], torch=torch.__version__,
                         numpy=numpy.__version__, platform=platform.platform(),
                         cpu_threads=torch.get_num_threads(),
                         cuda_available=torch.cuda.is_available()),
        config={name: value for name, value in vars(args).items() if name != 'json'},
        results=[],
    )
    temp_root = os.environ.get('TMPDIR')
    if not temp_root and Path('/tmp/kilo2').is_dir():
        temp_root = '/tmp/kilo2'
    with tempfile.TemporaryDirectory(prefix='kai-prefetch-bench-', dir=temp_root) as temporary:
        for source in sources:
            if source == 'synthetic':
                rows = SyntheticRows(specs, read_delay_ms=args.read_delay_ms)
            else:
                path = Path(temporary) / 'rows.u32'
                MmapRows.write(path, specs)
                rows = MmapRows(path, specs)
            try:
                for layout in layouts:
                    total = args.warmup + args.steps
                    if layout == 'fixed':
                        requests, fetch = fixed_workload(rows, args, total)
                    else:
                        requests, fetch = planned_workload(
                            rows, args, total, packing=layout == 'packed')
                    runs = [run_depth(args, depth, requests, fetch)
                            for depth in args.depths]
                    baseline = runs[0]
                    for run_result in runs[1:]:
                        run_result['step_time_ratio_to_depth0'] = (
                            run_result['step_ms_p50'] / baseline['step_ms_p50'])
                        run_result['throughput_ratio_to_depth0'] = (
                            run_result['end_to_end_supervised_tokens_per_second'] /
                            baseline['end_to_end_supervised_tokens_per_second'])
                    equivalent = all(
                        run_result['losses'] == baseline['losses'] and
                        run_result['final_weight_sha256'] == baseline['final_weight_sha256']
                        for run_result in runs[1:])
                    if not equivalent:
                        raise RuntimeError(
                            f'{source}/{layout}: prefetch changed losses or final weights')
                    report['results'].append(dict(
                        source=source, layout=layout,
                        read_delay_ms=args.read_delay_ms if source == 'synthetic' else 0.0,
                        equivalent_across_depths=equivalent, runs=runs))
            finally:
                if isinstance(rows, MmapRows):
                    rows.close()
    return report


def format_report(report):
    lines = [
        'Data prefetch A/B (CPU, one thread)',
        f"Python {report['environment']['python']} | torch {report['environment']['torch']} | "
        f"NumPy {report['environment']['numpy']} | {report['environment']['platform']}",
        'GPU prefetch: not implemented; pinned bytes and extra VRAM are measured/reported as zero.',
    ]
    for result in report['results']:
        lines.extend([
            '',
            f"[{result['source']}/{result['layout']}] read_delay={result['read_delay_ms']:.3f} ms/sample "
            f"equivalent={result['equivalent_across_depths']}",
            'depth  wait p50/p95 ms   step p50/p95 ms   supervised tok/s   '
            'peak RSS MiB  raw/tensor KiB  pinned KiB  queue max/peak  VRAM extra MiB',
        ])
        for run_result in result['runs']:
            prefetch = run_result['prefetch']
            lines.append(
                f"{run_result['depth']:>5}  "
                f"{run_result['wait_ms_p50']:>7.3f}/{run_result['wait_ms_p95']:<7.3f}  "
                f"{run_result['step_ms_p50']:>8.3f}/{run_result['step_ms_p95']:<7.3f}  "
                f"{run_result['end_to_end_supervised_tokens_per_second']:>16.1f}  "
                f"{run_result['peak_rss_bytes'] / (1 << 20):>12.2f}  "
                f"{prefetch['peak_raw_bytes'] / 1024:>5.1f}/"
                f"{prefetch['peak_tensor_bytes'] / 1024:<5.1f}  "
                f"{run_result['pinned_bytes'] / 1024:>10.1f}  "
                f"{run_result['queue']['max_depth']:>5}/{run_result['queue']['peak_outstanding']:<5}  "
                f"{run_result['extra_vram_bytes'] / (1 << 20):>14.2f}")
    return '\n'.join(lines)


def main(argv=None):
    args = parse_args(argv)
    report = run(args)
    print(format_report(report))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                             encoding='utf-8')
        print(f'JSON report: {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

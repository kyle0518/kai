"""Single-node launch and token-weighted reduction shared by DDP and FSDP2."""
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

# Rank 0 builds the token cache and the PLE index inside the process group while the other
# ranks wait in a broadcast, which can take far longer than the NCCL watchdog default.
DEFAULT_TIMEOUT_MINUTES = 60


def timeout_minutes():
    raw = os.environ.get('KAI_PG_TIMEOUT_MINUTES')
    if raw is None:
        return DEFAULT_TIMEOUT_MINUTES
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError('KAI_PG_TIMEOUT_MINUTES must be a number of minutes') from error
    if not 0 < value <= 24 * 60:
        raise ValueError('KAI_PG_TIMEOUT_MINUTES must be between 0 and 1440 minutes')
    return value


def launch(stage, argv, count, device, *, fsdp2=False, context_parallel=False):
    import torch
    if count < 2:
        raise ValueError('--nproc requires at least two processes; omit it for ordinary training')
    if 'LOCAL_RANK' in os.environ:
        raise ValueError('Do not nest --nproc inside torchrun; use --ddp or --fsdp2 there')
    if stage == 'rl' or device not in ('cuda', 'cpu'):
        raise ValueError('DDP supports CPT, SFT and QAT on CUDA (or CPU for integration tests)')
    if device == 'cuda' and count > torch.cuda.device_count():
        raise ValueError(f'Requested {count} DDP ranks but only {torch.cuda.device_count()} GPUs are visible')
    entry = Path(__file__).resolve().parents[1] / 'kai'
    if context_parallel:
        if stage != 'cpt':
            raise ValueError('Context parallelism requires CPT')
        flags = ('--parallelism', 'cp-fsdp2' if fsdp2 else 'cp')
        layout = ('CP + FSDP2: sequence, model and optimizer sharded across ranks' if fsdp2 else
                  'CP: sequence split across ranks, model and optimizer replicated on each rank')
    elif fsdp2:
        flags = ('--fsdp2',)
        layout = 'FSDP2: parameters, gradients and optimizer state are sharded'
    else:
        flags = ('--ddp',)
        layout = 'DDP: each rank needs a complete model and optimizer'
    print(f'KAI | {count} ranks | {layout}', file=sys.stderr, flush=True)
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
           '--nnodes=1', '--local-addr=127.0.0.1', f'--nproc-per-node={count}',
           str(entry), 'train', stage, *flags, *argv]
    from .progress import option
    from .progress_style import notebook_events, notebook_view, relay_notebook

    # The parent owns IPython; only rank zero produces the child events.
    # A generated notebook already handles relay, and JSON remains untouched.
    mode = option(argv, '--log-format') or os.environ.get('KAI_LOG_FORMAT', 'text')
    view = notebook_view(sys.stdout) if mode != 'json' and not notebook_events() else None
    code = relay_notebook(cmd, view) if view is not None else subprocess.run(cmd, check=False).returncode
    if code:
        raise SystemExit(code)


@dataclass
class Group:
    rank: int
    size: int
    local: int
    backend: str

    @classmethod
    def open(cls, device, stack):
        import torch
        import torch.distributed as dist

        local = int(os.environ.get('LOCAL_RANK', '-1'))
        size = int(os.environ.get('WORLD_SIZE', '1'))
        if local < 0 or size < 2 or int(os.environ.get('LOCAL_WORLD_SIZE', '0')) != size:
            raise ValueError('DDP needs single-node torchrun with at least two ranks, or use --nproc N')
        if device == 'cuda':
            if local >= torch.cuda.device_count():
                raise ValueError(f'LOCAL_RANK {local} is not a visible CUDA device')
            torch.cuda.set_device(local)
        elif device != 'cpu':
            raise ValueError('DDP supports CUDA/NCCL and CPU/Gloo only')
        backend = 'nccl' if device == 'cuda' else 'gloo'
        timeout = timedelta(minutes=timeout_minutes())
        dist.init_process_group(backend=backend, timeout=timeout)

        def close():
            # A timed FSDP2 pause may already have closed the group to unblock
            # peers after a checkpoint-collective failure.
            if dist.is_initialized():
                dist.destroy_process_group()

        stack.callback(close)
        return cls(dist.get_rank(), dist.get_world_size(), local, backend)

    def wrap(self, model, device, *, batched_grad_copy=False):
        from torch.nn.parallel import DistributedDataParallel

        options = {}
        if batched_grad_copy:
            from inspect import signature

            if 'batched_grad_copy' not in signature(DistributedDataParallel).parameters:
                raise RuntimeError('Batched DDP gradient copies require a PyTorch build with '
                                   'DistributedDataParallel(batched_grad_copy=...), such as torch 2.12')
            # zero_grad(set_to_none=True) releases the previous bucket views.
            # Coalesce the next copies while keeping DDP's usual all-reduce.
            options['batched_grad_copy'] = True
        wrapper = DistributedDataParallel(model, device_ids=[self.local] if device.type == 'cuda' else None,
                                          broadcast_buffers=False, gradient_as_bucket_view=True, **options)
        # loss_sum chooses autocast from the training model, including when wrapped by DDP.
        wrapper._kai_amp = getattr(model, '_kai_amp', None)
        return wrapper

    def numbers(self, value, device):
        import torch
        import torch.distributed as dist
        x = torch.tensor([value], dtype=torch.long, device=device)
        output = [torch.empty_like(x) for _ in range(self.size)]
        dist.all_gather(output, x)
        return [item.item() for item in output]

    def all_finite(self, finite, device):
        """Reduce one flag instead of gathering one integer from every rank."""
        import torch
        import torch.distributed as dist

        flag = torch.tensor([0 if finite else 1], dtype=torch.int64, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return flag.item() == 0


def backward(wrapper, local_batches, fallback, group, global_tokens, scaler, pad, device, *,
             track_components=False, mtp_depth=None):
    """One DDP average for the whole optimizer step; dummy-only ranks contribute zero, never duplicate data."""
    import torch
    import torch.distributed as dist
    from .train import loss_sum

    total, components = None, None
    count = len(local_batches)
    base = getattr(wrapper, 'module', wrapper)
    if hasattr(base, '_kai_copy_stream'):
        from .activations import prefetch
        local_batches = prefetch(base, local_batches, pad)
    sharded = getattr(wrapper, '_kai_fsdp2', False)
    with ExitStack() as accumulation:
        if sharded and count > 1 and getattr(wrapper, '_kai_fsdp_delay', False):
            from .fsdp2 import defer_sync
            accumulation.enter_context(defer_sync(wrapper))
        for index, batch in enumerate(local_batches):
            last = index + 1 == count
            if last:
                accumulation.close()
            sync = nullcontext() if sharded or last else wrapper.no_sync()
            with sync:
                # Token-planned ranks pad with None and consume their deterministic
                # packed/padded fallback directly. Legacy uneven tails instead contain
                # an empty list; keep the historical one-row fallback contract so
                # collate() never sees an empty batch. Both paths have zero token weight.
                if batch is None:
                    effective = fallback
                elif isinstance(batch, (list, tuple)) and not batch:
                    from .variable import VariableLengthBatch

                    effective = fallback if isinstance(fallback, VariableLengthBatch) else [fallback]
                else:
                    effective = batch
                ce = loss_sum(wrapper, effective, pad, device,
                              track_components=track_components, mtp_depth=mtp_depth)
                scale = group.size / global_tokens if batch else 0.0
                if track_components:
                    ce, parts = ce
                    weighted = parts * scale
                    components = weighted if components is None else components + weighted
                value = ce * scale
                scaler.scale(value).backward()
            total = value.detach() if total is None else total + value.detach()
    if components is not None:
        # One small collective, with the same token weights as the update.
        reduced = torch.cat((total.view(1), components))
        dist.all_reduce(reduced)
        reduced /= group.size
        return reduced[0], reduced[1:]
    dist.all_reduce(total)
    return total / group.size

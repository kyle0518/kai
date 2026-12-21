"""Single-node launch and token-weighted reduction shared by DDP and FSDP2."""
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys


def launch(stage, argv, count, device, *, fsdp2=False):
    import torch
    if count < 2:
        raise ValueError('--nproc requires at least two processes; omit it for ordinary training')
    if 'LOCAL_RANK' in os.environ:
        raise ValueError('Do not nest --nproc inside torchrun; use --ddp or --fsdp2 there')
    if stage == 'rl' or device not in ('cuda', 'cpu'):
        raise ValueError('DDP supports CPT, SFT and QAT on CUDA (or CPU for integration tests)')
    if device == 'cuda' and count > torch.cuda.device_count():
        raise ValueError(f'Requested {count} DDP ranks but only {torch.cuda.device_count()} GPUs are visible')
    entry = Path(__file__).resolve().parents[1] / 'lai'
    flag = '--fsdp2' if fsdp2 else '--ddp'
    layout = ('FSDP2: parameters, gradients and optimizer state are sharded'
              if fsdp2 else 'DDP: each rank needs a complete model and optimizer')
    print(f'Lai | {count} ranks | {layout}', file=sys.stderr, flush=True)
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
           '--nnodes=1', '--local-addr=127.0.0.1', f'--nproc-per-node={count}',
           str(entry), 'train', stage, flag, *argv]
    from .progress import option
    from .progress_style import notebook_events, notebook_view, relay_notebook

    # The parent owns IPython; only rank zero produces the child events.
    # A generated notebook already handles relay, and JSON remains untouched.
    mode = option(argv, '--log-format') or os.environ.get('LAI_LOG_FORMAT', 'text')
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
        dist.init_process_group(backend=backend)
        stack.callback(dist.destroy_process_group)
        return cls(dist.get_rank(), dist.get_world_size(), local, backend)

    def wrap(self, model, device):
        from torch.nn.parallel import DistributedDataParallel
        wrapper = DistributedDataParallel(model, device_ids=[self.local] if device.type == 'cuda' else None,
                                          broadcast_buffers=False, gradient_as_bucket_view=True)
        # loss_sum chooses autocast from the training model, including when wrapped by DDP.
        wrapper._lai_amp = getattr(model, '_lai_amp', None)
        return wrapper

    def numbers(self, value, device):
        import torch
        import torch.distributed as dist
        x = torch.tensor([value], dtype=torch.long, device=device)
        output = [torch.empty_like(x) for _ in range(self.size)]
        dist.all_gather(output, x)
        return [item.item() for item in output]


def backward(wrapper, local_batches, fallback, group, global_tokens, scaler, pad, device, *,
             track_components=False, mtp_depth=None):
    """One DDP average for the whole optimizer step; dummy-only ranks contribute zero, never duplicate data."""
    import torch
    import torch.distributed as dist
    from .train import loss_sum

    total, components = None, None
    for index, batch in enumerate(local_batches):
        # DDP requires that all ranks participate, including a partially empty final global batch.
        # FSDP2 synchronizes each microbatch so unsharded gradients never
        # accumulate between backwards. DDP still reduces only the last one.
        sync = (nullcontext() if getattr(wrapper, '_lai_fsdp2', False) or index + 1 == len(local_batches)
                else wrapper.no_sync())
        with sync:
            ce = loss_sum(wrapper, batch or [fallback], pad, device, track_components=track_components,
                          mtp_depth=mtp_depth)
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

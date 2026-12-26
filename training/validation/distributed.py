"""Deterministic validation sharding and collective-safe microbatch schedules."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ValidationDistribution:
    rank: int = 0
    world_size: int = 1
    data_world_size: int = 1
    mode: str = "single"
    group: object = None
    device: object = None

    @classmethod
    def from_training(cls, *, group=None, sharded=False, parallelism=None, device=None):
        if group is None:
            return cls(device=device, mode=parallelism or "single")
        mode = "fsdp2" if sharded else parallelism or "ddp"
        data_world = 1 if mode in ("mp", "mp-pipeline") else group.size
        return cls(rank=group.rank, world_size=group.size, data_world_size=data_world,
                   mode=mode, group=group, device=device)

    @property
    def sharded(self):
        return self.data_world_size > 1

    @property
    def process_group(self):
        """Return a torch process group when the trainer supplied one.

        KAI's ``Group`` is a small launcher wrapper rather than a torch group, so
        it intentionally falls back to torch's default global group.  Accepting a
        real ProcessGroup here also keeps subgroup collectives on that subgroup.
        """
        if self.group is None or self.world_size <= 1:
            return None
        import torch.distributed as dist

        candidate = getattr(self.group, "process_group", self.group)
        return candidate if isinstance(candidate, dist.ProcessGroup) else None

    def collective(self, value, op="MAX"):
        if self.group is None or self.world_size <= 1:
            return value
        import torch
        import torch.distributed as dist

        tensor = torch.tensor([value], dtype=torch.int64, device=self.device)
        operation = dist.ReduceOp.MAX if op == "MAX" else dist.ReduceOp.SUM if op == "SUM" else None
        if operation is None:
            raise ValueError(f"Unsupported validation collective operation: {op}")
        dist.all_reduce(tensor, op=operation, group=self.process_group)
        return int(tensor.item())

    def synchronize_error(self, error):
        """Propagate a rank-local failure to every rank before training continues."""
        if self.group is None or self.world_size <= 1:
            return None if error is None else f"{type(error).__name__}: {error}"
        import torch.distributed as dist

        message = None if error is None else f"{type(error).__name__}: {error}"
        messages = [None] * self.world_size
        dist.all_gather_object(messages, message, group=self.process_group)
        return next((item for item in messages if item), None)


def example_length(row):
    if hasattr(row, "length"):
        return int(row.length)
    if isinstance(row, dict):
        return len(row["prompt"]) + len(row["target"])
    return len(row[0]) + len(row[1])


def supervised_length(row):
    if hasattr(row, "target"):
        return len(row.target)
    if isinstance(row, dict):
        return len(row["target"])
    return len(row[1])


def shard_indices(rows, *, rank, world_size):
    """Longest-processing-time assignment; every selected index occurs once."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid validation rank/world size")
    lengths = [example_length(row) for row in rows]
    loads = [0] * world_size
    shards = [[] for _ in range(world_size)]
    for index in sorted(range(len(rows)), key=lambda value: (-lengths[value], value)):
        target = min(range(world_size), key=lambda value: (loads[value], value))
        shards[target].append(index)
        loads[target] += lengths[index]
    return sorted(shards[rank])


def make_batches(rows, *, batch_size, token_budget=None, length_bucketing=True):
    """Pack complete rows; an oversized row is emitted alone, never truncated."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("validation batch_size must be a positive integer")
    if token_budget is not None and (isinstance(token_budget, bool)
                                     or not isinstance(token_budget, int) or token_budget < 1):
        raise ValueError("validation token_budget must be a positive integer")
    indices = list(range(len(rows)))
    if length_bucketing:
        indices.sort(key=lambda index: (example_length(rows[index]), index))
    batches, current, tokens = [], [], 0
    for index in indices:
        length = example_length(rows[index])
        if current and (len(current) >= batch_size
                        or (token_budget is not None and tokens + length > token_budget)):
            batches.append([rows[value] for value in current])
            current, tokens = [], 0
        current.append(index)
        tokens += length
    if current:
        batches.append([rows[value] for value in current])
    return batches


def align_batches(batches, distribution, fallback):
    """Pad forward schedules so FSDP2 collective counts match on every rank."""
    batches = list(batches)
    count = distribution.collective(len(batches), "MAX")
    real_count = len(batches)
    batches.extend([None] * (count - real_count))
    return batches, fallback, real_count


def chunk_rows(rows, max_tokens):
    """Bound sequence logits by re-forwarding supervised target chunks.

    Earlier target tokens become context for the next chunk, preserving exact
    next-token supervision while reducing the projected vocabulary rectangle.
    """
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("chunked_ce_tokens must be a positive integer")
    result = []
    for row in rows:
        if hasattr(row, "target"):
            target, prompt = row.target, row.prompt
        elif isinstance(row, dict):
            target, prompt = row["target"], row["prompt"]
        else:
            target, prompt = row[1], row[0]
        for start in range(0, len(target), max_tokens):
            chunk = target[start:start + max_tokens]
            context = list(prompt) + list(target[:start])
            if hasattr(row, "prompt"):
                result.append(type(row)(context, list(chunk)))
            elif isinstance(row, dict):
                result.append({"prompt": context, "target": list(chunk)})
            else:
                result.append((context, list(chunk)))
    return result


def max_duration_and_peak(distribution, seconds, peak_bytes):
    if distribution.group is None or distribution.world_size <= 1:
        return seconds, peak_bytes
    import torch
    import torch.distributed as dist

    values = torch.tensor([seconds, peak_bytes], dtype=torch.float64, device=distribution.device)
    dist.all_reduce(values, op=dist.ReduceOp.MAX, group=distribution.process_group)
    return float(values[0]), int(values[1].item())


__all__ = ["ValidationDistribution", "example_length", "supervised_length", "shard_indices",
           "make_batches", "align_batches", "chunk_rows", "max_duration_and_peak"]

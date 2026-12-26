"""Gradient-free validation execution with token-weighted distributed metrics."""
from __future__ import annotations

import math
from time import perf_counter

from .distributed import (ValidationDistribution, align_batches, chunk_rows, example_length,
                          make_batches, max_duration_and_peak, shard_indices, supervised_length)
from .metrics import SCORING_VERSION, DatasetResult, Metrics


class ValidationInterrupted(RuntimeError):
    """Validation stopped before completion; callers must not publish a score."""


def resolve_batch_size(requested, *, fallback=1):
    """Resolve ``auto`` to a planner-probed value or the safe minimum."""
    if requested == "auto":
        return fallback
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise ValueError("validation batch_size must be auto or a positive integer")
    return requested


class ValidationExecutor:
    def __init__(self, model, pad, device, config, *, distribution=None, loss_fn=None):
        self.model = model
        self.pad = pad
        self.device = device
        self.config = config
        self.distribution = distribution or ValidationDistribution(device=device)
        self.loss_fn = loss_fn
        if self.loss_fn is None:
            from ..train import loss_sum

            self.loss_fn = loss_sum
        self._resolved_batch_size = None
        self._resolved_batch_sizes = {}

    def _context(self):
        import torch

        if self.config.inference_mode:
            return torch.inference_mode()
        return torch.no_grad()

    def _loss(self, rows, *, budget=None):
        if self.config.padding_free:
            # Execute every sample without padding. The validation-owned path is
            # deliberately model-agnostic: recurrent and attention layers see
            # exactly one independent sequence, so state cannot cross samples.
            # Align forward counts as well as batch counts for DDP/FSDP2; dummy
            # forwards participate in collectives but never enter the metric.
            count = len(rows)
            forwards = self.distribution.collective(count, "MAX")
            total = None
            for index in range(forwards):
                if self._budget_requested(budget):
                    raise ValidationInterrupted("validation was interrupted")
                value = self.loss_fn(
                    self.model, [rows[index if index < count else 0]], self.pad, self.device,
                    **({"selective_logits": False} if not self.config.selective_logits else {}))
                if index < count:
                    total = value if total is None else total + value
            return total
        if not self.config.selective_logits:
            return self.loss_fn(self.model, rows, self.pad, self.device, selective_logits=False)
        return self.loss_fn(self.model, rows, self.pad, self.device)

    def _budget_requested(self, budget):
        if budget is None:
            return False
        requested = bool(budget.requested(self.distribution.group, self.device))
        if self.distribution.group is not None:
            requested = bool(self.distribution.collective(int(requested), "MAX"))
        return requested

    @staticmethod
    def _is_oom(error):
        text = str(error).lower()
        return isinstance(error, RuntimeError) and ("out of memory" in text or "cuda oom" in text)

    def _probe_batch_size(self, selection, dataset_name, level, *, budget=None):
        """Try complete, longest-first batches and keep the largest safe size."""
        import torch

        # Probe the same transformed rows used by real execution. In particular,
        # chunked CE must split long targets before probing or a size-one trial
        # can OOM even though the actual chunked path would fit.
        probe_rows = (chunk_rows(selection, self.config.chunked_ce_tokens)
                      if self.config.chunked_ce else selection)
        count = min(len(probe_rows), 32)
        # Every rank sees the same deterministic selection and therefore executes
        # the same probe collectives even when its later data shard differs.
        order = sorted(range(len(probe_rows)),
                       key=lambda index: (-example_length(probe_rows[index]), index))[:count]
        candidates = []
        size = 1
        while size <= count:
            candidates.append(size)
            size *= 2
        chosen = 1
        for size in candidates:
            if self._budget_requested(budget):
                raise ValidationInterrupted(f"{dataset_name} {level} validation was interrupted")
            rows = [probe_rows[index] for index in order[:size]]
            batches = make_batches(rows, batch_size=size, token_budget=self.config.token_budget,
                                   length_bucketing=self.config.length_bucketing)
            trial = batches[0]
            success = True
            failure = None
            try:
                with self._context():
                    self._loss(trial, budget=budget)
            except ValidationInterrupted:
                raise
            except Exception as error:
                failure = error
                success = False
                if self._is_oom(error) and getattr(self.device, "type", None) == "cuda":
                    torch.cuda.empty_cache()
            state = 1 if success else (0 if self._is_oom(failure) else -1)
            if self.distribution.group is not None and self.distribution.world_size > 1:
                import torch.distributed as dist

                flag = torch.tensor([state], dtype=torch.int32, device=self.device)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.distribution.process_group)
                state = int(flag.item())
            if state < 0:
                raise failure if failure is not None else RuntimeError("Peer validation batch-size probe failed")
            success = state == 1
            if not success:
                if size == 1:
                    raise RuntimeError("Validation batch-size probe failed even at batch size 1") from failure
                break
            chosen = len(trial)
            if chosen < size:
                break  # The token budget, not the row cap, is now the limiting factor.
        self._resolved_batch_size = chosen
        return chosen

    def _reset_peak(self):
        if getattr(self.device, "type", None) == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats(self.device)

    def _peak(self):
        if getattr(self.device, "type", None) == "cuda":
            import torch

            return int(torch.cuda.max_memory_allocated(self.device))
        return 0

    def _run_batches(self, local_batches, fallback, *, budget, dataset_name, level):
        """Run one aligned schedule; return a collective-wide failure class."""
        import torch

        loss_sum, valid_tokens = 0.0, 0
        interrupted = False
        failure = None
        failure_state = 0  # 0 success, 1 OOM, 2 interrupted, 3 fatal
        for batch in local_batches:
            if self._budget_requested(budget):
                interrupted = True
                break
            real = batch is not None
            if not real:
                batch = fallback
            try:
                value = self._loss(batch, budget=budget)
            except ValidationInterrupted:
                interrupted = True
                failure_state = 2
            except Exception as error:
                failure = error
                failure_state = 1 if self._is_oom(error) else 3
            if self.distribution.group is not None and self.distribution.world_size > 1:
                # A peer may fail before reaching this point. Synchronize every
                # batch so no rank enters the final metric reduce with a
                # different collective sequence.
                import torch.distributed as dist

                flag = torch.tensor([failure_state], dtype=torch.int32, device=self.device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.distribution.process_group)
                failure_state = int(flag.item())
                if failure_state == 2:
                    interrupted = True
                elif failure_state and failure is None:
                    failure = (RuntimeError("Peer validation forward ran out of memory")
                               if failure_state == 1 else RuntimeError("Peer validation forward failed"))
            if failure_state:
                break
            if real:
                loss_sum += float(value.detach().double().item())
                valid_tokens += sum(supervised_length(row) for row in batch)
        return loss_sum, valid_tokens, interrupted, failure, failure_state

    def run(self, dataset, selection, *, level, step, tokens_seen, batch_size=None, budget=None):
        if len(selection) == 0:
            raise ValueError("Validation selection is empty")
        requested_batch_size = self.config.batch_size if batch_size is None else batch_size
        # Auto probing is part of validation cost and can be the memory high-water
        # mark. Start accounting before it and do not reset the peak afterward.
        self._reset_peak()
        cache_key = (dataset.name, level, selection.digest)
        resolved_batch_size = self._resolved_batch_sizes.get(cache_key)
        probe_seconds = 0.
        if requested_batch_size == "auto" and resolved_batch_size is None:
            if self._budget_requested(budget):
                raise ValidationInterrupted(f"{dataset.name} {level} validation was interrupted")
            was_training = getattr(self.model, "training", False)
            self.model.eval()
            probe_started = perf_counter()
            try:
                with self._context():
                    resolved_batch_size = self._probe_batch_size(
                        selection, dataset.name, level, budget=budget)
            finally:
                probe_seconds = perf_counter() - probe_started
                self.model.train(was_training)
            self._resolved_batch_sizes[cache_key] = resolved_batch_size
        batch_size = resolve_batch_size(requested_batch_size, fallback=resolved_batch_size or 1)
        distribution = self.distribution
        rows = selection
        if distribution.sharded:
            indices = shard_indices(rows, rank=distribution.rank, world_size=distribution.data_world_size)
            local_rows = [rows[index] for index in indices]
        else:
            local_rows = list(rows)
        fallback = [rows[0]]
        if self.config.chunked_ce:
            local_rows = chunk_rows(local_rows, self.config.chunked_ce_tokens)
            fallback = chunk_rows(fallback, self.config.chunked_ce_tokens)[:1]

        was_training = getattr(self.model, "training", False)
        self.model.eval()
        started = perf_counter()
        loss_sum, valid_tokens = 0.0, 0
        interrupted = False
        failure = None
        try:
            with self._context():
                while True:
                    local_batches = make_batches(
                        local_rows, batch_size=batch_size, token_budget=self.config.token_budget,
                        length_bucketing=self.config.length_bucketing)
                    local_batches, fallback, _ = align_batches(local_batches, distribution, fallback)
                    loss_sum, valid_tokens, interrupted, failure, failure_state = self._run_batches(
                        local_batches, fallback, budget=budget, dataset_name=dataset.name, level=level)
                    if failure_state == 1 and batch_size > 1:
                        # A probe covers the longest transformed rows, but real
                        # shards can still have a different memory shape. Retry
                        # the whole dataset at one row for auto and explicit
                        # sizes alike; partial metrics are discarded and every
                        # rank makes the same retry.
                        if getattr(self.device, "type", None) == "cuda":
                            import torch

                            torch.cuda.empty_cache()
                        batch_size = 1
                        self._resolved_batch_sizes[cache_key] = 1
                        continue
                    break
        finally:
            seconds = probe_seconds + perf_counter() - started
            peak = self._peak()
            self.model.train(was_training)
        if failure is not None:
            raise failure
        if interrupted:
            raise ValidationInterrupted(f"{dataset.name} {level} validation was interrupted")
        if distribution.sharded:
            import torch
            import torch.distributed as dist

            values = torch.tensor([loss_sum, valid_tokens, seconds, peak], dtype=torch.float64,
                                  device=self.device)
            dist.all_reduce(values, op=dist.ReduceOp.SUM, group=distribution.process_group)
            timing = torch.tensor([seconds, peak], dtype=torch.float64, device=self.device)
            dist.all_reduce(timing, op=dist.ReduceOp.MAX, group=distribution.process_group)
            loss_sum, valid_tokens = float(values[0]), int(values[1].item())
            seconds, peak = float(timing[0]), int(timing[1].item())
        else:
            seconds, peak = max_duration_and_peak(distribution, seconds, peak)
        global_metrics = Metrics(loss_sum, valid_tokens, len(selection), seconds, peak)
        if not math.isfinite(global_metrics.loss_sum):
            raise FloatingPointError(f"Non-finite validation loss for {dataset.name}")
        # Accessing loss also rejects an empty global denominator.
        _ = global_metrics.loss
        return DatasetResult(name=dataset.name, role=dataset.role, level=level, step=step,
                             tokens_seen=tokens_seen, fingerprint=dataset.fingerprint,
                             source_fingerprint=dataset.source_fingerprint,
                             selection_digest=selection.digest, scoring_version=SCORING_VERSION,
                             metrics=global_metrics, selection=selection.spec)

    def run_all(self, datasets, selections, *, level, step, tokens_seen, batch_size=None, budget=None):
        results = {}
        for name in datasets:
            results[name] = self.run(datasets[name], selections[name], level=level, step=step,
                                     tokens_seen=tokens_seen, batch_size=batch_size, budget=budget)
        return results


__all__ = ["ValidationExecutor", "ValidationInterrupted", "resolve_batch_size"]

# Multi-dataset validation

[Home](../../README.md) · **English** · [繁體中文](validation.zh-TW.md) · [Command reference](cli-reference.md)

`--validation-config` opts a CPT or SFT run into multi-level, multi-dataset validation. Without it, `--validation-windows`, `--eval-every`, legacy validation, and legacy best-checkpoint selection keep their existing behavior.

Validation is gradient-free. It never changes the learning rate, stops training, or publishes a result when interrupted.

## Configure datasets and levels

```yaml
default_kind: cpt

datasets:
  - name: traditional-chinese
    path: ../data/validation/target.jsonl
    role: target
  - name: english
    path: ../data/validation/english.jsonl
    role: retention
  - name: code
    path: ../data/validation/code
    file: heldout.jsonl
    role: retention

quick:
  max_rows: 128
  max_tokens: 20000
  method: stratified
  seed: 42

batch_size: auto
token_budget: 8192
baseline_full: true
final_full: true

scheduler:
  mode: auto
  basis: tokens
  quick_budget: 0.03
  full_budget: 0.02
  min_quick_tokens: 1
  min_full_tokens: 1
  checkpoint_aware: true

selection:
  objective: traditional-chinese
  metric: loss
  mode: min
  constraints:
    english:
      max_relative_increase: 0.02
      max_absolute_increase: 0.05

monitoring:
  degradation_warn: 0.05
  degradation_info: 0.01
  overfit_gap: 0.10
  stagnation_window: 5
  stagnation_relative: 0.005
```

Dataset and benchmark paths resolve relative to the YAML file. A dataset `path` may be a JSONL file or a directory. Directory loading uses `file` when supplied, otherwise `validation.jsonl`, or the only JSONL file in an evaluation-only directory. `default_kind` may be `cpt` or `sft`; an individual dataset can override it with `kind`.

- CPT rows contain non-empty `text`. Documents are tokenized into the same bounded windows as training.
- SFT rows use the supported dialogue schemas, including `messages`, `conversations`, and `instruction`/`input`/`output`. Only the final assistant answer is supervised.
- At least one dataset must have `role: target`. Additional target or retention datasets are allowed; names are not tied to a language or domain.
- Dataset fingerprints include source content, tokenizer, kind, maximum length, and observed lengths. Changed data or protocol cannot silently update a comparable baseline.

## Quick, Full, and Final Full

| Level | Data | Purpose |
| --- | --- | --- |
| Quick | Deterministic supervised-length quartiles with row and/or supervised-token caps | Frequent, lower-cost signal |
| Full | Every row in every configured dataset | Comparable baseline and best-checkpoint selection |
| Final Full | Full validation at the terminal step, unless restored from the same step | Final report and final best-checkpoint decision |

Quick uses four supervised-length strata. SHA-256 ordering and largest-remainder allocation make selection reproducible. When the budget can afford one row from each stratum, each stratum is represented. Rows that exceed the remaining supervised-token budget are skipped whole; they are never truncated. Prompt tokens do not consume the supervised-token budget.

The default recurring cost budgets are 3% for Quick and 2% for Full. They are independent of the capability-benchmark budget. `--eval-every N` sets explicit step intervals; `--eval-every auto` uses the configured adaptive budgets; `--eval-every 0` disables both periodic levels while retaining baseline and Final Full behavior. On resume, omitting `--eval-every` preserves the saved scheduler. An explicit `N`, `auto`, or `0` overrides it.

Monitoring is read-only. It reports target movement, retention degradation, train/validation gaps, and comparable-protocol stagnation, but never alters LR or terminates training.

## Metrics and execution

Each dataset keeps its own loss. Distributed global loss is:

```text
sum(rank LossSum) / sum(rank ValidTokens)
```

Rank-average losses are never used. Metrics record `loss_sum`, `valid_tokens`, examples, elapsed seconds, peak memory, and tokens/s. Quick and Full results are comparable only when level, dataset fingerprint, source, selection digest, and scoring version match.

Validation has its own batch size and optional token budget. `batch_size: auto` probes complete transformed batches and falls back to batch size 1 on a real OOM. `--eval-batch-size N|auto` overrides the YAML for a run and is stored in the checkpoint for resume. Optional controls include length bucketing, validation-owned padding-free packed batches, chunked cross-entropy, selective logits, and a gzip token cache. Training batch size and gradient accumulation do not control validation memory use.

Interrupted or incomplete validation publishes no history row, report, scheduler observation, or best-checkpoint update.

## Best checkpoints

Add `selection` to the YAML and pass `--save-best`:

```sh
./kai train cpt --data work/data/cpt --output work/runs/cpt \
  --model Qwen/Qwen3.5-2B \
  --validation-config configs/validation.yaml \
  --eval-every auto --save-best --keep-best-previous
```

Only complete, finite, protocol-comparable Full results are eligible. The objective may be any configured dataset and may use `loss` or `perplexity`, in `min` or `max` mode. Retention constraints are checked against the Full baseline. A Quick-only baseline can select the first unconstrained Full result; constrained selection requires a Full baseline.

An improving Full candidate is saved immediately as `checkpoint.best.pt` with an atomic `checkpoint.best.json` checksum/score sidecar. The ordinary checkpoint is refreshed after a newly promoted best, including an unscheduled Full result, and after completed validation at scheduled save steps. The validation engine retains `checkpoint.best.prev.pt` and its sidecar even without `--keep-best-previous` so a rotated ordinary checkpoint still has its referenced best. A temporary `checkpoint.best.recovery.pt` and sidecar may exist during interrupted rotation; do not delete them until recovery. Resume selects the exact recorded best step and score, not simply the newest readable best. Best checkpoints contain the effective validation configuration, dataset identities, scheduler, history, baselines, and promoted best state, so `--resume checkpoint.best.pt` remains independently resumable.

`--best-loss-ema` is legacy-only. Multi-dataset selection always uses the raw configured objective.

## Capability benchmarks

```yaml
benchmark:
  backend: command
  tasks:
    - ../benchmarks/capability.jsonl
  dataset_paths:
    - ../benchmarks/capability.jsonl
  training_paths:
    - ../data/cpt
  batch_size: 1
  run_at_end: true
  asynchronous: true
  output_name: benchmark
```

`backend: lm_eval` runs the installed `lm_eval` worker for named tasks. `backend: command` reads `KAI_BENCHMARK_COMMAND`; the command must contain `{checkpoint}` and `{output}` placeholders. Placeholders expand inside argv items, including forms such as `--checkpoint={checkpoint}`.

Before inference, local benchmark files are checked for exact file duplicates and normalized text overlap with configured training paths. Instruction/output SFT records and pretty-printed JSON are supported. Missing or unextractable inputs are reported as `unchecked`, never as a passed contamination check. Benchmark status is persisted in `benchmark/benchmark.json`; interrupted workers and stale or malformed results are reconciled on resume.

## Standalone evaluation

```sh
./kai evaluate --checkpoint work/runs/cpt/checkpoint.best.pt \
  --validation-config configs/validation.yaml --mode full \
  --output work/reports/cpt-full --device cuda
```

`--mode quick|full` is required. The command accepts a checkpoint file or run directory, reconstructs the model without an optimizer, and writes `validation.json`, `validation.md`, `validation-history.json`, and `evaluation.json`. It reuses a checkpoint baseline only when dataset fingerprints, roles, and selection digests match. `--batch-size auto` honors the YAML setting; `--max-length` overrides checkpoint tokenization length. Add `--benchmark` to run the configured capability benchmark. Token caching follows the shared data-cache options and uses `<cache>/validation` unless disabled.

## Output and resume

- `metrics.jsonl`: periodic level, per-dataset losses, validation tokens, timing, throughput, and monitoring issues.
- `validation.json` / `validation.md`: latest complete result and terminal table.
- `validation-history.json`: every complete result.
- `summary.json`: effective eval policy, validation totals, scheduler state, best state, and capability benchmarks.
- `training-report.md`: final training and validation report.

Resume inherits the effective validation YAML, dataset fingerprints, evaluation batch size, scheduler, baselines, history, and best state. Changing the configuration or source hashes is rejected rather than comparing incomparable scores.

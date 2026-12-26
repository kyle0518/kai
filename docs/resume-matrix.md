# Checkpoint resume consistency matrix (task 07)

Branch: `test/resume-matrix`
Baseline: `82cd35b19176cd1f757389f1a16916199d057ec1` (`main`)
Scope: tests, fixtures, worker and documentation only. No trainer, CLI, Plan,
checkpoint format, compatibility allowlist or training default is changed.

## Run

From the worktree root, with the project virtualenv:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest tests.test_resume_matrix -v
```

Workers set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`TOKENIZERS_PARALLELISM=false`, and `HF_HUB_OFFLINE=1`; the test process and
workers set Torch intra-op threads to one and attempt to set the inter-op pool
to one as well. Each A/B/C run is a fresh Python process. Workers have a
180 s timeout (GPU: 300 s; two-rank `torchrun`: 300 s). Data and weights stay in
`TemporaryDirectory`.

Opt-in GPU case:

```sh
KAI_TEST_GPU=1 .venv/bin/python -m unittest \
  tests.test_resume_matrix.ResumeMatrixTests.test_gpu_bfd_amp_checkpoint_tolerance -v
```

Opt-in two-rank CPU/Gloo cases (DDP and FSDP2):

```sh
KAI_TEST_DISTRIBUTED=1 .venv/bin/python -m unittest \
  tests.test_resume_matrix.DistributedResumeMatrixTests -v
```

## Existing coverage reused, not duplicated

- `test_sft.py`: exact ordinary SFT final weights; seed mismatch rejection.
- `test_distributed.py`: two-rank DDP empty-tail resume, rank token counts,
  validation/finalize recovery.
- `test_fsdp2.py`: FSDP2 pause/save/upload failures and exact SFT/DualLoop resume.
- `test_mtp.py`: sampled depth continuity, short/no-auxiliary gradients,
  exact SFT MTP weights and optimizer.
- `test_token_batching.py`: deterministic epoch plans, rank balance, empty-tail
  fallback, bad-attempt cursor and omitted-flag policy inheritance.
- `test_skip_bad_batch.py`: attempt/step separation, fail-fast and safety limits.
- `test_periodic_validation.py` / `test_timebox.py`: best checkpoint, validation
  schedule, finalize/publish phase recovery.
- `test_best_checkpoint.py`: best-checkpoint integrity and rotation;
  `--restore-best` is deliberately weight-only and is not an ordinary resume.

## New cases and comparison axes

| Case | New coverage |
|---|---|
| CPT + BFD + chunked CE | Real tiny model, two epochs, interruption at step 1 (mid-epoch) and step 3 (epoch boundary), exact continuation to step 4 |
| SFT mixed lengths + padded token budget | Deliberate long/short prompts and answers, incomplete final microbatch, injected bad attempt, `attempt != step`, omitted batching flags inherited on resume |
| SFT + BFD + bad skip | Bad attempt at step 2 and exact post-resume data/state |
| Dense QAT | Legal one-step local SFT parent, QAT resume, master weights, optimizer, quantization signature and fixed-input quantized logits |
| MTP + BFD | Sampled depth 1/2, short samples, chunked CE, depth/NTP/MTP loss continuity |
| Two-rank DDP / FSDP2 + Packing | Opt-in CPU/Gloo `torchrun`, real per-rank traces, empty-tail `None` microbatches, rank token counts, collective-count continuity and exact final archives |
| Validation | Periodic validation steps, next-trigger exclusion, interruption before/after periodic and final evaluation, finalize-only recovery, final best sidecar |
| Best-checkpoint fault | Interruption after a replacement best archive but before its sidecar; previous valid archive/sidecar rollback followed by fresh-process resume |
| Normal checkpoint faults | Torn temporary write preserves old primary; truncated primary resolves `.prev` and resumes in a fresh process; failure between rotation and publish recovers `.prev`; no fallback fails; incompatible data fingerprint, packing, model and CE policies are rejected through the real preflight |

CPU-only comparison-policy unit tests also exercise per-dtype GPU tolerances,
maximum-deviation reporting and bitwise signed-zero rejection without requiring
a CUDA device.

Every successful update records data identity (prompt/target tokens or packed
input/label/mask/sample IDs), successful step, attempt, supervised-token
denominator, loss, gradient norm, LR, MTP depth, every parameter, optimizer
buffers, scaler and Python/NumPy/Torch/CUDA RNG state. Fresh workers seed
Python, NumPy and Torch from the same `--seed` before resume preflight; the
trainer also performs its normal Torch seeding. RNG is **not** part of the
checkpoint format: equality here verifies continued behavior on the current
deterministic CPU path (data shuffling and MTP depth use local seeded
generators), not a claim that arbitrary stochastic operations are restorable.
All four module-level generator states must match on this path. Final archives
are also loaded and compared field by field. Metrics
comparison excludes timing, paths, per-run counters and calibration; it includes
epoch, validation triggers and losses. CPU requires bit equality. Cursor, data
identity and discrete metadata always require exact equality. GPU floating
tensors use tolerances selected independently by each tensor's dtype: FP64
`atol=rtol=1e-12`, FP32 `1e-5`, FP16 `2e-3`, BF16 `2e-2`; the helper reports
maximum absolute deviations for trace metrics and each final state section. A
mismatch names the first step and field.

## Integration demonstration (no compatibility bypass)

The real integration point remains `training/train.py::train`:

1. `resolve_checkpoint(args.resume)` at the beginning of resume preflight.
2. `resolve_batching_args(args, saved)` before rebuilding epoch plans.
3. `loss_config.resolve(args, saved)` before constructing the CE policy.
4. `resume(...)` calls `model_flags.check_resume_switches`,
   `data_cache.resume_matches` / reviewed `data_cache_compat` bridges, then
   restores parameters, optimizer, scaler and `extra`.
5. `extra.attempt` and `extra.consecutive_bad_batches` drive data-cursor resume;
   `extra.phase` drives `timebox.finalization_mode`.

The tests invoke the public `training.sft.main` entry point and do not patch
compatibility checks. If an integrator changes `training/train.py`, `training/
cli.py`, `training/plan_training.py`, `training/data_cache_compat.py`, source
hashing, or the sources already listed in checkpoint `signature.source_sha256`,
they must update the reviewed compatibility signatures through the normal
integration process. This branch neither supplies nor bypasses those hashes.

## Layered / not executed

- **Two-rank DDP/FSDP2 + Packing**: implemented as opt-in CPU/Gloo tests. They
  use `tests.process_utils.run_command`, which puts `torchrun` in a new session
  and kills the parent process group plus detached descendants on timeout.
  Each rank writes its own trace; the parent compares post-resume data, token
  denominators, collectives, RNG/state digests and final archives. CPU/Gloo
  execution does not substitute for NCCL testing.
- **Validation merge/multi-dataset**: not present on this `main` baseline. The
  shared working tree has uncommitted validation-engine work, which this branch
  intentionally does not import. The new validation cases cover the existing
  single-split schedule and finalize phase, not merged datasets.
- **CUDA/NCCL/AMP**: GPU test is opt-in and skipped when unavailable. No GPU
  result is claimed on this CPU-only host.
- **Best score across resume**: existing semantics intentionally start a fresh
  best-selection stream in each output directory. The test checks continuation
  of periodic triggers/final score and recomputes the expected resumed-output
  best from post-checkpoint validations, not equality with the source run's
  earlier best metadata.
- **WSD/warmup**: unchanged; interruption uses existing safe checkpoints and
  never changes the total schedule. Broader WSD combinations remain with the
  existing `test_wsd_lion.py` / `test_lr_schedule.py` suites.

See `docs/resume-matrix-results.md` for measured results and commands.

# Resume matrix measured results

Baseline SHA: `82cd35b19176cd1f757389f1a16916199d057ec1`
Branch: `test/resume-matrix`
Host: Linux aarch64, Python 3.12.16, Torch 2.12.0+cu130,
Transformers 5.27.1, Accelerate 1.16.0, tokenizers 0.23.3, NumPy 2.5.5.
Distributed backends: Gloo available: **true**; MPI available: **false**.
CUDA available: **false** (0 devices).

Commands:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ubuntu/kai/.venv/bin/python -m unittest tests.test_resume_matrix -v
KAI_TEST_DISTRIBUTED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ubuntu/kai/.venv/bin/python -m unittest \
  tests.test_resume_matrix.DistributedResumeMatrixTests -v
KAI_TEST_GPU=1 /home/ubuntu/kai/.venv/bin/python -m unittest \
  tests.test_resume_matrix.ResumeMatrixTests.test_gpu_bfd_amp_checkpoint_tolerance -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ubuntu/kai/.venv/bin/python -m unittest tests.test_sft tests.test_full \
  tests.test_token_batching tests.test_periodic_validation tests.test_mtp \
  tests.test_best_checkpoint -v
```

## Results

| Suite | Status | Tests | Duration |
|---|---|---:|---:|
| `tests.test_resume_matrix` | **PASS** | 19 run: 16 passed, 3 skipped | 229.641 s |
| `DistributedResumeMatrixTests` (DDP + FSDP2, two-rank CPU/Gloo) | **PASS** | 2 passed | 53.306 s |
| Selected existing regressions | **PASS** | 76 passed | 105.645 s |
| CUDA BF16/AMP real-device case | **UNTESTED** | 1 skipped: no CUDA | — |
| Validation merge/multi-dataset | **UNTESTED** | absent from this baseline | — |
| NCCL | **UNTESTED** | no CUDA devices | — |

The three skips in the default matrix are the two opt-in distributed cases,
which passed in their separate run, and the opt-in CUDA case. There were no
failures or errors in the final runs. Earlier matrix iterations exposed only
test-harness issues (unseeded module RNGs and a terminal-rotation fixture); they
did not establish a production defect.

## First divergence and maximum error

- CPU resume matrix: **no divergence**. Maximum absolute tensor/metric deviation:
  **0**. CPU tensors are compared bitwise, including signed zero.
- Two-rank DDP/FSDP2 CPU/Gloo: **no divergence** on either rank. Maximum
  absolute tensor/metric deviation: **0**.
- CUDA: **not measured**. The opt-in test reports maximum absolute deviations
  for post-resume trace metrics and final `full`/`optimizer`/`scaler` sections
  when run on a CUDA host. CPU-only unit tests verify the per-dtype tolerance
  policy and maximum-deviation reporting.

## Integration demonstration

Every A/B/C training run starts a fresh worker process and invokes the real
`training.sft.main` entry point. The workers wrap `train.update`,
`train.checkpoint`, `train.validate` and distributed collectives for
observation/fault injection; they do not replace `train.resume`,
`resolve_checkpoint`, batching/CE resolution or compatibility checks.

The corrupt-primary case interrupts after a real step-2 training checkpoint,
truncates `checkpoint.pt`, and resumes through the real `.prev` resolution and
restore path in another process. The compatibility case mutates real saved
signatures and requires the actual preflight to reject changed data fingerprints,
packing policy, model settings and CE settings. See `docs/resume-matrix.md` for
the integration points and coverage axes.

## Delivery files

- `tests/test_resume_matrix.py`
- `tests/resume_helpers.py`
- `tests/resume_matrix_worker.py`
- `docs/resume-matrix.md`
- `docs/resume-matrix-results.md`
- `docs/resume-matrix-files.sha256` (SHA-256 signed-file list; excludes itself)

No production file, CLI default, Plan, checkpoint format or compatibility
allowlist was changed. No dataset, weight or large artifact is included.

## Limits

- No CUDA/NCCL/AMP result is claimed on this host. FSDP2 was exercised with
  CPU/Gloo only.
- Combined two-rank Packing is implemented and passed on CPU/Gloo;
  validation-merge/multi-dataset coverage is not present on this baseline.
- RNG equality applies to the deterministic path only. Fresh workers seed
  Python, NumPy and Torch from the same `--seed`; the checkpoint format itself
  does not persist RNG state, so arbitrary stochastic operators are not covered.
- Best-selection metadata is invocation-local by existing design.
- No tolerance was relaxed to make a CPU case pass.

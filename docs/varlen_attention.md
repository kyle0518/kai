# Packed Full Attention adapter

Branch: `feat/varlen-attention`

Baseline: local committed `main` at `82cd35b19176cd1f757389f1a16916199d057ec1`.

This branch adds a packed-only Full Attention adapter. It does **not** change
`training/train.py`, the CLI, Plan decisions, `data_cache_compat.py`, source
hashing, Gated DeltaNet, or training defaults. Those integration points remain
with the integrator.

## API

```python
from kai_model.varlen_attention import attention_packed, probe

report = probe(module, device, dtype, training=model.training)
output = attention_packed(
    module, q, k, v,
    cu_seqlens=cu_seqlens,
    max_seqlen=max_seqlen,
    dropout=dropout,
)
```

- `q`: `[1, Hq, T, D]`, post-Q/K normalization and post-RoPE.
- `k`, `v`: `[1, Hkv, T, D]`; `Hq` must be divisible by `Hkv`.
- `cu_seqlens`: int32 or int64 tensor on the same device, shape `[N+1]`, starting
  at zero, ending at `T`, strictly increasing.
- `max_seqlen`: positive Python integer upper bound on each segment length.
- Return: `[1, T, Hq, D]`, before sigmoid gate and `o_proj`.

The caller retains the existing `varlen.py::_attention_forward` Q/K
normalization, per-sample RoPE positions, gate, output projection, cache checks,
and packed boundary format. No dense `T x T` mask is constructed.

## Packed-only backend selection

Selection is stored on each Full Attention module, not in global config:

```python
module.kai_varlen_attention_backend = 'auto'           # default
module.kai_varlen_attention_backend = 'native'         # require native
module.kai_varlen_attention_backend = 'segmented-sdpa' # force fallback
module.kai_require_native_attention = True              # optional hard requirement
```

- `auto` uses native only when `module.config._attn_implementation` is a
  supported FlashAttention backend. Explicit ordinary `eager`/`sdpa` settings
  are preserved and use segmented SDPA.
- `native` is a packed-only opt-in. If the ordinary backend is eager/SDPA, the
  adapter selects an installed FlashAttention 4/3/2 backend for packed calls
  without changing `module.config`; normal sequences and inference keep their
  original backend.
- `segmented-sdpa` always uses the existing per-sample causal SDPA fallback.
- Required native plus an unsupported static condition raises `RuntimeError`.
  Available-kernel OOM, non-finite, and device errors propagate; they are never
  converted into fallback.

`probe` is diagnostic and executes one tiny native varlen forward when native
is selected. With `training=True` it also executes backward using the module's
configured `attention_dropout`. If that value is nonzero and the loaded native
varlen API explicitly accepts `dropout_p`, the probe passes the configured value
and sets `dropout_checked=True`. A zero-dropout module is probed with zero
dropout and leaves `dropout_checked=False`; this avoids introducing dropout into
FA2 head-dimension-256 backward configurations that only support zero dropout.
A nonzero real training dropout without `dropout_p` selects segmented SDPA (or
raises when native is required), avoiding silent dropout omission. Call `probe`
once before a run, not per layer. The per-layer `attention_packed` path uses
non-executing inspection.

## Supported native conditions

The only native adapter in this branch targets the repository pin:

- Transformers `5.27.1`, through `ALL_ATTENTION_FUNCTIONS` and its
  `flash_attention_forward` varlen integration.
- CUDA and an available FlashAttention 2/3/4 package/backend.
- The target GPU meets the pinned Transformers compatibility matrix: FA3 needs
  compute capability >= 8.0 and FA4 needs >= 9.0. Explicit native mode skips an
  incompatible installed backend and selects a compatible one when available.
- `float16` or `bfloat16`.
- Positive head dimension `<= 256`, divisible by 8.
- Positive integral GQA grouping.
- Causal attention, original `module.scaling`, per-segment RoPE positions supplied
  by the caller, and training backward.
- Nonzero training dropout only when the loaded varlen function explicitly
  exposes `dropout_p`; otherwise the packed call uses segmented SDPA or fails
  when native is required.

No other adapter is provided. Unsupported static conditions select segmented
SDPA unless native is required. The fallback repeats K/V for GQA and calls SDPA
once per segment with `is_causal=True` and no attention mask.

Boundary validation is cached by tensor identity and `_version`. Reuse the same
`cu_seqlens` tensor across layers to avoid a CUDA-to-host boundary sync in every
layer; ordinary in-place boundary changes invalidate the cache. Pass the
original int64 collator tensor rather than creating a fresh int32 tensor in
each layer—the adapter converts it after cached validation.

## Integration call site

In `kai_model/varlen.py::_attention_forward`, keep everything through RoPE and
replace only the backend dispatch (currently `_flash_varlen` /
`_segmented_attention`) with:

```python
dropout = 0.0 if not self.training else self.attention_dropout
output = varlen_attention.attention_packed(
    self, query_states, key_states, value_states,
    cu_seqlens=cu,
    max_seqlen=max(end - start for start, end in ranges),
    dropout=dropout,
)
```

Import `from kai_model import varlen_attention` lazily at the packed call site.
Do not change `_linear_forward` in this branch. The model-level regression in
`tests/test_varlen_attention.py` injects exactly this call point while running
the real `packed_collate -> varlen._attention_forward -> attention_packed` path.

Before wiring the call site, the integrator must add the new source to the
existing compatibility/signature path:

- `kai_model/varlen_attention.py`: new adapter hash.
- `kai_model/varlen.py`: packed Full Attention call-site hash.
- `training/train.py`: include both when packed execution is enabled and record
  the selected backend/probe in `packed_execution`.
- `training/arguments.py` and `training/cli.py`: only if exposing a new public
  packed-backend option; keep current defaults unchanged.
- `training/data_cache_compat.py`: add any reviewed resume bridge rather than
  bypassing `pre_cpt_tokens_match` or source checks.

The test injection is not a replacement for those production signature changes.

## Executable integration demo

`evaluation/demo_varlen_attention.py` runs the real `qwen.load_model`,
`packed_collate`, SFT loss, backward, and isolated-example comparison. Because
the production dispatch remains integrator-owned, it temporarily injects
`attention_packed` at `varlen._segmented_attention`; it does not bypass model
loading or compatibility checks.

```bash
python -m evaluation.demo_varlen_attention \
  --model /path/to/Qwen3.5-snapshot --device cuda --dtype bfloat16 \
  --backend native --lengths 1,3,2
```

For a CPU fallback run, use `--device cpu --backend segmented-sdpa`. The demo
prints the probe record, exact packed attention call count, packed/isolated loss,
and fails if they do not match.

## Reproduce

CPU regressions are single-threaded and offline:

```bash
cd /tmp/kilo2/varlen-attention
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/ubuntu/kai/.venv/bin/python -c \
"import torch, unittest; torch.set_num_threads(1); torch.set_num_interop_threads(1); \
names=['tests.test_varlen_attention', 'tests.test_varlen', 'tests.test_attention', \
'tests.test_variable', 'tests.test_validation_packing', 'tests.test_sft']; \
suite=unittest.defaultTestLoader.loadTestsFromNames(names); \
result=unittest.TextTestRunner(verbosity=2).run(suite); raise SystemExit(not result.wasSuccessful())"
```

GPU correctness and actual native call-count evidence:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/ubuntu/kai/.venv/bin/python -m unittest \
  tests.test_varlen_attention.VarlenAttentionModelIntegrationTests -v
```

GPU benchmark (run in an independent GPU environment):

```bash
python -m evaluation.bench_varlen_attention \
  --model /path/to/Qwen3.5-snapshot --device cuda --dtype bfloat16 \
  --lengths 1,3,16,64 --warmup 3 --repeats 10 --require-native \
  --json /tmp/kilo2/varlen-attention-bench.json
```

Add `--trace /tmp/kilo2/varlen-attention-trace.json` for a Chrome trace. The
benchmark fixes the model/config, total tokens, segmentation and dtype; reports
median/p90 latency, tokens/s, peak allocated memory, output/loss/Q-K-V gradient
error, and the exact native varlen Python call count. Non-finite values or
errors beyond dtype-specific tolerances fail with a nonzero exit instead of
producing a successful result. Exit code `2` means a clear environment skip;
`--require-native` turns a skip into exit code `1`.

## Environment and limitations

The development host provides PyTorch `2.12.0+cu130`, Transformers `5.27.1`, and
no CUDA device or FlashAttention package. Therefore native GPU execution and
performance numbers must come from the GPU commands above.

CPU results on this branch:

- Combined `test_varlen_attention`, `test_varlen`, `test_attention`,
  `test_variable`, `test_validation_packing`, and `test_sft`: 65 tests, 60 passed,
  5 skipped (two new CUDA tests plus three existing environment skips).
- `tests.test_varlen_attention`: 20 tests, 18 passed, 2 CUDA tests skipped.
- `py_compile` passed for all four new Python files.
- Benchmark CPU path printed the expected skip reason; `--require-native`
  returned exit code 1.
- The executable CPU demo passed with matching packed and isolated SFT losses.
- A broader `unittest.discover` run completed 797 tests with 4 failures,
  11 errors, and 13 skips. Those failures are outside the changed files:
  missing `data/benchmarks/v01/manifest.json`, subprocess interpreters without
  Torch/Transformers, and planner/checkpoint-compatibility assertions. No
  `test_varlen_attention` test failed. That broader run preceded the final probe
  regression; the targeted run above includes it.

CPU tests exercise fallback correctness, gradients, boundaries, causality,
dropout, SFT supervision, backend restrictions, target-GPU capability selection,
and error propagation. No datasets, weights, traces, or large benchmark
artifacts are stored in Git. Native GPU execution and performance numbers were
not measured on this host and must come from the GPU commands above.

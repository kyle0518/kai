# Native variable-length Gated DeltaNet

[Home](../README.md) · [Variable-length packing](variable-length.md) · [繁體中文](varlen-gdn.zh-TW.md)

`kai_model.varlen_gdn` is an opt-in packed execution path for Qwen3.5 Dense and
MoE Gated DeltaNet layers. The existing `kai_model.varlen` wrapper remains the
default and executes one stock forward per sample. The native path runs one
causal convolution and one FLA gated-delta-rule call for the whole physical row,
without constructing an attention mask or changing training CLI defaults.

## Requirements and limits

- CUDA, PyTorch, Transformers, `causal-conv1d` and `flash-linear-attention` (or
  the compatible `fla-core` distribution) must already be installed.
- The installed causal-convolution API must accept `seq_idx`; the FLA API must
  accept `cu_seqlens`, `cu_seqlens_cpu` and `initial_state`. Packed forward and
  the requested backward must agree with isolated calls to the same operators.
- Packed input is cache-free and has shape `[1, T, hidden_size]`. Padding masks,
  generation caches, FLA graph mode and context parallelism are not used.
- `max_seqlen` must equal the longest sample. Boundaries must start at zero,
  increase strictly, end at `T`, and match the optional Python `ranges`.
- Boundary tensors are immutable batch metadata. In-place mutation through
  `.data` is not tracked by PyTorch's tensor version counter and must not be
  used while a prepared batch is cached. Tensors created by `torch.inference_mode`
  have no version counter; `prepare` creates ordinary versioned derived metadata,
  but automatic caching on such a source is disabled. Use `prepare` once and
  `prepared_scope` for inference batches.
- This branch does not wire the path into `training/train.py`, the shared CLI,
  planner, `data_cache_compat.py`, source magazines or run signatures. The
  integration points are listed below.

## Quick start

The example builds a real random Qwen3.5 module and never downloads weights:

```bash
# CPU: explicitly demonstrates auto fallback to the existing segmented path.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m examples.varlen_gdn_integration --device cpu --mode auto

# Isolated GPU: require native packed operators and exercise learned S0.
.venv/bin/python -m examples.varlen_gdn_integration \
  --device cuda --dtype bfloat16 --mode native --s0
```

Exit status `2` means native mode was required but the capability probe rejected
the installed packed path. It is not converted into a silent fallback.

## Library API

```python
from kai_model import varlen, varlen_gdn

varlen.attach(model)  # existing packed/attention wrapper
print(varlen_gdn.attach(model, mode="auto"))  # or mode="native" / "off"

ranges = ((0, 5), (5, 8), (8, 10))
cu = torch.tensor([0, 5, 8, 10], dtype=torch.int32, device=device)
prepared = varlen_gdn.prepare(
    total=10, device=device, cu_seqlens=cu, max_seqlen=5, ranges=ranges)

with varlen_gdn.prepared_scope(prepared):
    output = model(
        input_ids, cu_seqlens=cu, max_seqlen=5,
        kai_seq_ranges=ranges, use_cache=False)
```

For a single layer, call `forward_packed(module, hidden_states, ...)` with the
same boundary arguments and optional `prepared=`/`capability=`. `prepare` copies
and validates the CUDA boundaries once, creates an `int32` device boundary
tensor, an `int64` CPU boundary copy for FLA, and the convolution `seq_idx`.
Passing `cu_seqlens_cpu` prevents FLA from copying device boundaries to the host
in every decoder layer. Without an explicit prepared object, metadata is cached
on the boundary tensor and reused by later layers and checkpoint
recomputation. The cache key includes the tensor pointer and mutation version.

`attach(model, mode="auto")` probes each attached GDN layer before the run and
keeps the segmented path when unavailable. `mode="native"` raises
`NativeGDNUnavailable`; `mode="off"` keeps the existing path without probing.
Unpacked inputs always use the original class forward. For autocast training,
pass `dtype=<expected autocast dtype>` when attaching outside an active
autocast context; runtime capability selection always uses the effective
projection dtype.

## Capability report

`probe(module, device, dtype, training=True)` runs small packed-versus-isolated
forward checks and, for training, input/weight and recurrent-state backward
checks on the actual installed operators. The report includes:

- `available`, `available_forward`, `available_backward`, `validated`;
- `support`: `full`, `forward-only`, `partial`, `none`, or `unvalidated` for the
  internal `_execute=False` preflight;
- `actual_operators`, per-operator status and maximum absolute/relative error;
- installed versions, project pins, API parameter names, S0 mode and limitations.

Missing packages, CPU-only execution and unsupported APIs produce an
unavailable report. OOM, non-finite values and fatal CUDA errors propagate
unchanged. A version mismatch is reported as a limitation; a successful actual
packed forward/backward comparison, not an import or version check, determines
availability.

## Learned initial state

With `kai_s0`, the packed path expands the same parameter to `[N, HV, K, V]` and
passes it as FLA `initial_state`. Each segment therefore starts from the same
learned value, while autograd accumulates all segment gradients into the single
parameter. Without `kai_s0`, `initial_state=None` gives a zero initial state.
No recurrent state is carried between samples.

## Integration checklist

The shared trainer integration must:

1. Prepare boundaries once per microbatch from canonical `VariableLengthBatch`
   metadata, before decoder layers and checkpoint recomputation.
2. Attach after `varlen.attach`; choose auto/native behavior consistently on all
   ranks and include the effective backend in the run signature.
3. Keep auto fallback and explicit required-native failure behavior aligned with
   `training.acceleration.route_gdn`; do not bypass the configured dispatcher.
4. Preserve S0 class swaps and checkpoint semantics, and cover Dense and MoE in
   GPU acceptance tests.
5. Decide explicitly how the native backend affects source magazines, cache
   compatibility and resume validation before enabling any shared CLI flag.

## Verification and benchmark

Run CPU regressions on a shared machine with one thread:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest -v tests.test_varlen_gdn
```

The suite checks outputs, loss, input and every parameter gradient (including
convolution and S0), boundary isolation, checkpoint recomputation, metadata
validation, probe classification and attach modes. It covers Dense and MoE,
grouped key/value heads, segments longer than one FLA chunk, autocast dtype
selection, probe RNG preservation, inference-mode metadata, generator ranges
and single-parse fallback behavior. CUDA acceptance tests run only when a GPU
is available and skip when native packed backward is unavailable.

On an isolated GPU, benchmark a fixed 4,096 decoder tokens across 1, 8 and 32
samples plus a long-tail case:

```bash
.venv/bin/python -m evaluation.bench_varlen_gdn \
  --tokens 4096 --warmup 3 --repeats 20 --s0 \
  --json evaluation/varlen-gdn-benchmark.json
```

`--model` accepts only a local checkpoint directory; Hub downloads are disabled.
The report contains cold first-call time, steady-state median forward+backward
latency, tokens/s, peak allocated/reserved bytes and per-path convolution/GDN
call counts. Native counts must stay at one per layer while segmented counts
scale with sample number. This development machine has no CUDA device or FLA /
causal-conv1d installation, so GPU timings and native-kernel acceptance remain
pending; no timing result is claimed here.

### Recorded CPU validation

Environment: Python 3.12.16, PyTorch 2.12.0+cu130, Transformers 5.27.1,
`torch.cuda.is_available() == False`; neither FLA nor causal-conv1d is installed.

- `python -m unittest -v tests.test_varlen_gdn`: **33 tests, OK, 5 skipped**
  (the CUDA acceptance class).
- Existing `tests.test_varlen tests.test_s0`: **20 tests, OK**.
- Offline integration demo in CPU auto mode: segmented fallback, zero output
  difference versus isolated stock forwards.
- Benchmark partition invariants passed for 1/8/32 samples and long-tail inputs;
  the benchmark CLI returns its explicit CUDA-unavailable skip on this machine.

# CUDA training acceleration

[Home](../README.md) · **English** · [繁體中文](attention.zh-TW.md)

KAI’s Qwen3.5-2B backbone has **6 full-attention layers** and **18 Gated DeltaNet layers**. They use different acceleration paths. [Pinned model configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)

## Full attention: PyTorch SDPA on CUDA

With the default `--attention-backend auto`, CUDA training uses SDPA and does not require a separately installed `flash-attn` package. PyTorch chooses a kernel according to the GPU, dtype, tensor shape and mask. It may use FlashAttention or another kernel; KAI does not force FlashAttention. The existing causal mask and padding behavior are unchanged. `--attention-backend eager` selects the reference implementation. The actual setting is recorded in `run.json`. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

```bash
./kai doctor
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt
```

### Optional external FlashAttention

Both standard CUDA setup and `./kai setup` detect visible GPU architectures and consider external FlashAttention backends. KAI installs only a compatible candidate; it does not switch training away from SDPA. Each backend reports AVAILABLE (FA2/3 target forward/backward verified; FA4 package/import verified), UNSUPPORTED, SKIPPED or FAILED. Use the GPU verification/throughput comparison before enabling it.

- FA2 uses pinned `flash-attn==2.8.3.post2` on eligible SM8/SM9 devices (also SM100/SM120 with CUDA 12.8+). Prefer an ABI-matched official wheel; without one, a matching local CUDA compiler builds the pinned source. FA3 uses the pinned upstream Hopper source on SM90; the empty/yanked PyPI FA3 package is never installed. Source builds can take time.
- FA4 uses a pinned official `flash-attn-4` beta wheel with CUTLASS DSL on compatible newer GPUs; the driver must support the DSL toolkit (CUDA 12.9 or 13.1, depending on the Torch CUDA family). FA2 and FA4 share package files, so setup preserves the installed one rather than overwriting it with the other. Mixed GPU machines can install a kernel for eligible cards, but a training configuration needs support on every participating GPU.
- SM75/T4 is not compatible with KAI's existing external FA2/FA3/FA4 interfaces. FA1 is too old for the pinned Transformers API, and the independently implemented Turing variant lacks the 256-wide attention heads required by Qwen3.5. SDPA still works without those packages. No third-party Turing fork is installed automatically.
- `--wheelhouse` stays fully offline and uses only matching binary wheels; native FA2/FA3 wheels must identify their Torch/CUDA/C++ ABI. Setup preserves the active PyTorch and training package pins. An optional failure does not prevent the required CUDA dependencies from being set up.

[Official FlashAttention supported hardware](https://github.com/Dao-AILab/flash-attention) · [CUTLASS DSL requirements](https://docs.nvidia.com/cutlass/4.6.2/media/docs/pythonDSL/quick_start.html)

<a id="delta-net"></a>
## Gated DeltaNet: required CUDA dependencies

CUDA setup installs pinned `flash-linear-attention[cuda]`, `causal-conv1d` and `liger-kernel` after PyTorch, without replacing the active PyTorch build. FLA and causal-conv1d accelerate linear attention and causal convolution, not full-attention SDPA. The plain Liger Kernel package supplies optional fused cross-entropy, RMSNorm and SwiGLU; it is installed by default but not enabled automatically. CPU and TPU setup do not install these CUDA packages.

New `--fused-ops liger` jobs use Liger RMSNorm on both Loop visits and Liger SwiGLU/RMSNorm in the stock MTP predictor. Same-stage resumes retain the recorded legacy scope and kernel version. `--compile block` uses a tensor-only post-mixer region where safe, while GDN/attention, LastKV cache handling and Loop/MTP scheduling stay native; selective MLP checkpoint boundaries and child hooks are preserved. Use Verify on the actual GPU to establish throughput and peak memory; a successful numerical and coverage check is not a speed guarantee.

```bash
bash training/setup-uv.sh
```

Activate the environment separately in your terminal:

```bash
source .venv/bin/activate
```

Optional environment verification:

```bash
./kai doctor
```

With an existing CUDA PyTorch environment, use `./kai setup` instead. The installer checks the official release catalog first and uses a matching wheel if one is published. If no wheel matches, setup moves straight to the pinned source build. If it must build `causal-conv1d`, install a CUDA toolkit with `nvcc` matching the active PyTorch CUDA build and a compatible C++ compiler. For offline setup, include both packages and their dependencies in a local `--wheelhouse`; use a causal-conv1d wheel built for the same Python, PyTorch, CUDA and C++ ABI. A primary-profile wheel is not interchangeable with a legacy-profile wheel. See the [supported profiles](guides/environment.md).

`doctor` verifies that both packages import and probes their CUDA forward and backward passes on the actual GPUs. Training also probes them before using them. Installed packages are not proof that a device supports every kernel; if a device fails the probe, KAI reports why and uses the PyTorch reference path.

If this run requires the accelerated path, add `--require-gdn-kernels` to fail when any participating GPU does not pass the probe. To compare the reference path, or after a CUDA kernel leaves the current process unable to continue, use `--gdn-kernels off` in a new process. This does not affect SDPA for full attention. DDP ranks probe their own GPUs and choose a common usable path; `--split-model` probes both GPUs. `run.json` records the path, reason and package versions per GPU. Exact resumption requires the same full-attention and GDN settings and package versions.

The pinned FLA 0.6.2 CUDA extra does not depend on causal-conv1d (that dependency belongs to its separate conv1d extra). KAI attempts causal-conv1d, FLA CUDA and plain Liger individually; a failed causal build does not prevent installing the other two, and dependency resolution cannot implicitly replace causal-conv1d with an unverified wheel. Setup reports each result, retains successful packages, and exits nonzero if a required package did not pass.

### Prebuild and export the causal-conv1d wheel

On a Linux GPU machine, prepare the target pinned Python/CUDA PyTorch profile without installing or compiling the kernels:

```bash
bash training/setup-uv.sh --skip-kernels
```

Check the actual CUDA toolkit. `nvidia-smi` reports driver compatibility; `nvcc --version` reports the installed compiler, and `torch.version.cuda` reports the PyTorch build. For CUDA 13.0 PyTorch, install a CUDA 13 toolkit if it is missing and point `CUDA_HOME` to its actual installation directory.

```bash
nvidia-smi
command -v nvcc && nvcc --version
.venv/bin/python -c 'import torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)'
```

Build with the prepared Python (or use the active Python in a separate compatible CUDA environment, matching either supported profile):

```bash
.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse
```

Finish installation with the exported wheel, for example, when the wheelhouse contains one matching wheel:

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

The script builds the checksum-verified PyPI source against the active PyTorch. It exports a compiled `.whl` and a JSON file with the exact Python, PyTorch, CUDA, C++ ABI and wheel checksum. It does not start training or replace PyTorch. Use `--source-archive PATH` to supply your own copy of the pinned source tarball.

Keep one wheelhouse per target environment. Copy the wheel and JSON to a matching Linux environment, and pass the `.whl` path to `bash training/setup-uv.sh --causal-wheel PATH_TO_WHEEL`, or use `./kai setup --causal-wheel PATH_TO_WHEEL` when CUDA PyTorch is already installed. Setup validates the wheel against the active ABI and installs the remaining dependencies normally; optionally validate the GPU kernels with `./kai doctor --require-gdn-kernels`. The exported wheel is **only** causal-conv1d; a fully offline `./kai setup --wheelhouse ...` also needs FLA and the other dependencies.

[FLA installation](https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/INSTALL.md) · [causal-conv1d project and wheels](https://github.com/Dao-AILab/causal-conv1d) · [Transformers local kernel selection](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py)

<a id="cpu-compilation-and-workers"></a>

## CPU compilation and workers

KAI automatically detects CPU affinity, cgroup CPU quotas and available RAM bounded by cgroup headroom, then shares that budget across local training ranks and concurrent Verify lanes.

- **causal-conv1d:** the pinned 1.7.0 source has three CUDA files (`nvcc --threads 4` each) and one C++ file, so at most four build jobs are useful. Auto chooses the highest job count whose estimated CPU and memory demand fits, with headroom reserved for the build process. Both wheel export and setup's source fallback print the decision. The builder's `--jobs N` takes precedence over `MAX_JOBS=N`; if neither is provided, no fixed two-job limit applies.
- **FlashAttention 2/3 source builds:** auto allocates Ninja `MAX_JOBS` and internal `NVCC_THREADS` using the number of actual architecture targets, available CPU and RAM. Explicit environment values take precedence. Source builds persist the native wheel and ABI/SHA manifest in the FlashAttention cache (default wheelhouse); a saved matching wheel, official prebuilt wheel or FlashAttention 4 installation does not compile native sources here.
- **Triton/GDN and Inductor:** cold, supported FLA candidate compilation uses the effective rank/lane CPU/RAM budget. `--gdn-compile-workers N` is an optional ceiling; `1` keeps serial compilation. GPU autotuning remains sequential. `torch.compile` sets its Inductor pool from the same budget, without a fixed 32-worker cap, unless `TORCHINDUCTOR_COMPILE_THREADS` is explicitly set.
- **Preparation:** `clean` and `prepare` size Python workers by the effective budget and useful input batches; `--jobs N` overrides. Tokenization shares CPU capacity across ranks and respects explicit `RAYON_NUM_THREADS`.

Memory-per-job costs are conservative scheduling estimates, not measured peak memory. If the RAM estimate is unavailable or even one job exceeds the available budget, auto falls back to one and a build may still need more RAM. CPU math thread settings in controlled benchmarks and asynchronous I/O/transactional pools are separate; they are not expanded as compiler jobs.

## Measure the effect

Use the same data split, sequence length, batch per update and model settings. Exclude model loading and first kernel compilation, then compare `supervised_tokens_per_second` and `peak_allocated_per_gpu` in `metrics.jsonl`. Do not count initialization, saving or network uploads as kernel throughput. Do not assume a backend change always uses the same fused kernel.

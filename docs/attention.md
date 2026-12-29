# CUDA training acceleration

[Home](../README.md) · **English** · [繁體中文](attention.zh-TW.md)

KAI’s Qwen3.5-2B backbone has **6 full-attention layers** and **18 Gated DeltaNet layers**. They use different acceleration paths. [Pinned model configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)

## Full attention: PyTorch SDPA on CUDA

With the default `--attention-backend auto`, CUDA training uses SDPA without a separately installed `flash-attn` package. PyTorch chooses a kernel according to the GPU, dtype, tensor shape and mask. It may use FlashAttention or another kernel; KAI does not force FlashAttention. The existing causal mask and padding behavior are unchanged. `--attention-backend eager` selects the reference implementation. The actual setting is recorded in `run.json`. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

```bash
./kai doctor
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt
```

<a id="delta-net"></a>
## Gated DeltaNet: required CUDA dependencies

CUDA setup installs pinned `flash-linear-attention[cuda]`, `causal-conv1d` and `liger-kernel` after PyTorch, without replacing the active PyTorch build. FLA and causal-conv1d accelerate linear attention and causal convolution, not full-attention SDPA. The plain Liger Kernel package supplies optional fused cross-entropy, RMSNorm and SwiGLU; it is installed by default but not enabled automatically. CPU and TPU setup do not install these CUDA packages.

```bash
bash training/setup-uv.sh
source .venv/bin/activate
./kai doctor
```

With an existing CUDA PyTorch environment, use `./kai setup` instead. The installer checks the official release catalog first and uses a matching wheel if one is published. If no wheel matches, setup moves straight to the pinned source build. If it must build `causal-conv1d`, install a CUDA toolkit with `nvcc` matching the active PyTorch CUDA build and a compatible C++ compiler. For offline setup, include both packages and their dependencies in a local `--wheelhouse`; use a causal-conv1d wheel built for the same Python, PyTorch, CUDA and C++ ABI.

`doctor` verifies that both packages import and probes their CUDA forward and backward passes on the actual GPUs. Training also probes them before using them. Installed packages are not proof that a device supports every kernel; if a device fails the probe, KAI reports why and uses the PyTorch reference path.

If this run requires the accelerated path, add `--require-gdn-kernels` to fail when any participating GPU does not pass the probe. To compare the reference path, or after a CUDA kernel leaves the current process unable to continue, use `--gdn-kernels off` in a new process. This does not affect SDPA for full attention. DDP ranks probe their own GPUs and choose a common usable path; `--split-model` probes both GPUs. `run.json` records the path, reason and package versions per GPU. Exact resumption requires the same full-attention and GDN settings and package versions.

### Prebuild and export the causal-conv1d wheel

On a Linux machine with CUDA PyTorch and a matching compiler already available, activate the same Python environment you intend to use for training. Build once before starting a GPU job:

```bash
python -m training.build_causal_conv1d_wheel --output wheelhouse
```

The script builds the checksum-verified PyPI source against the active PyTorch. It exports a compiled `.whl` and a JSON file with the exact Python, PyTorch, CUDA, C++ ABI and wheel checksum. It does not start training or replace PyTorch. Use `--source-archive PATH` to supply your own copy of the pinned source tarball, and `--jobs N` to set compiler parallelism.

Keep one wheelhouse per target environment. Copy the wheel and JSON to a matching Linux environment, and pass the `.whl` path to `bash training/setup-uv.sh --causal-wheel PATH_TO_WHEEL`, or use `./kai setup --causal-wheel PATH_TO_WHEEL` when CUDA PyTorch is already installed. Setup validates the wheel against the active ABI and installs the remaining dependencies normally; finish with `./kai doctor --require-gdn-kernels`. The exported wheel is **only** causal-conv1d; a fully offline `./kai setup --wheelhouse ...` also needs FLA and the other dependencies.

[FLA installation](https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/INSTALL.md) · [causal-conv1d project and wheels](https://github.com/Dao-AILab/causal-conv1d) · [Transformers local kernel selection](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py)

## Measure the effect

Use the same data split, sequence length, batch per update and model settings. Exclude model loading and first kernel compilation, then compare `supervised_tokens_per_second` and `peak_allocated_per_gpu` in `metrics.jsonl`. Do not count initialization, saving or network uploads as kernel throughput. Do not assume a backend change always uses the same fused kernel.

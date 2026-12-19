# CUDA training acceleration

[Home](../README.md) · **English** · [繁體中文](attention.zh-TW.md)

Kai’s Qwen3.5-2B backbone has **6 full-attention layers** and **18 Gated DeltaNet layers**. They use different acceleration paths. [Pinned model configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)

## Full attention: PyTorch SDPA on CUDA

With the default `--attention-backend auto`, CUDA training uses SDPA without a separately installed `flash-attn` package. PyTorch chooses a kernel according to the GPU, dtype, tensor shape and mask. It may use FlashAttention or another kernel; Kai does not force FlashAttention. The existing causal mask and padding behavior are unchanged. `--attention-backend eager` selects the reference implementation. The actual setting is recorded in `run.json`. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

```bash
./kai doctor
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt
```

<a id="delta-net"></a>
## Gated DeltaNet: optional local FLA and causal-conv1d

This path accelerates **linear attention and causal convolution**, not SDPA. By default, `./kai doctor` and CUDA training probe the locally available kernels. If the CUDA forward and backward checks pass, Kai enables them automatically; otherwise it prints why and falls back to the PyTorch reference path. Kai does not install or download kernels automatically. In a supported CUDA environment, keep the pinned PyTorch version and install compatible local packages. Match the causal-conv1d wheel to PyTorch, CUDA and Python. Building from source requires a matching CUDA toolkit, including `nvcc`.

```bash
torch_backend=$(python -c 'import torch; print("cu" + torch.version.cuda.replace(".", ""))')
uv pip install --torch-backend="$torch_backend" -r requirements.txt 'flash-linear-attention[cuda]==0.6.2'
uv pip install setuptools wheel packaging ninja
uv pip install --no-build-isolation 'causal-conv1d==1.7.0'
./kai doctor --require-gdn-kernels
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-gdn
```

If this run requires the accelerated path, add `--require-gdn-kernels` to fail when any participating GPU does not pass the probe. To compare the reference path, or after a CUDA kernel leaves the current process unable to continue, use `--gdn-kernels off` in a new process. This does not affect SDPA for full attention. DDP ranks probe their own GPUs and choose a common usable path; `--split-model` probes both GPUs. `run.json` records the path, reason and package versions per GPU. Exact resumption requires the same full-attention and GDN settings and package versions.

[FLA installation](https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/INSTALL.md) · [causal-conv1d project and wheels](https://github.com/Dao-AILab/causal-conv1d) · [Transformers local kernel selection](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py)

## Measure the effect

Use the same data split, sequence length, batch per update and model settings. Exclude model loading and first kernel compilation, then compare `supervised_tokens_per_second` and `peak_allocated_per_gpu` in `metrics.jsonl`. Do not count initialization, saving or network uploads as kernel throughput. Do not assume a backend change always uses the same fused kernel.

# GPU Linux environment

[Home](../../README.md) · **English** · [繁體中文](environment.zh-TW.md)

Install [uv as shown in the README](../../README.md#setup-and-shared-options), then run this from the KAI checkout in Bash. The host needs a visible NVIDIA GPU. Setup installs Python if needed. If no compatible causal-conv1d wheel is published, use a matching prebuilt wheel or install a CUDA toolkit with `nvcc` for the source build.

```bash
bash training/setup-uv.sh
```

Activate once per Bash shell:

```bash
source .venv/bin/activate
```

Optional environment verification (independent of activation):

```bash
./kai doctor
```

The script creates a local Python 3.12 environment and uses a published PyTorch wheel: CUDA 13.0 if `nvidia-smi` reports CUDA 13.0 or newer, or CUDA 12.6 if it reports CUDA 12.6–12.9. It does not fall back to a CPU build. If the driver reports CUDA 12.5 or older, update it first. [Official PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/#v2120)

- **Wrong Python:** `./kai doctor` prints the interpreter path. After activation it should be in `.venv/bin` and report Python 3.12. In a new shell, run `source .venv/bin/activate` again. If your notebook runs each command in its own shell, use `.venv/bin/python kai doctor` directly.
- **Old or broken `.venv`:** move it aside with `mv .venv .venv-old`, then rerun setup. Setup leaves the system Python and PyTorch alone.
- **Prebuild causal-conv1d first:** `bash training/setup-uv.sh --skip-kernels` prepares Python 3.12 and the pinned CUDA PyTorch without the kernel installers. With a matching actual toolkit/compiler, run `.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse`; then rerun setup with `--causal-wheel PATH_TO_WHEEL`. `nvidia-smi` reports driver compatibility, not whether `nvcc` is installed.
- **Already have a separate CUDA environment?** Activate that environment and run `./kai setup` from the checkout to install the training libraries without replacing its PyTorch. This alternative requires Python 3.11 or newer and working pip; it is not an extra step after the standard uv setup.
- **CPU-only development:** run `bash training/setup-uv.sh --cpu`, activate `.venv`, and use `./kai --help` or the offline tests. `./kai doctor` still requires a GPU.

GPU training uses native PyTorch SDPA for full attention. See [CUDA training acceleration](../attention.md) for the required Gated DeltaNet packages and how to reuse a prebuilt wheel. The checkout is the command-line application; no editable package install is needed.

Use `./kai` for new runs. Previously prepared datasets and checkpoints stay on disk; use the original checkout for them or prepare a new dataset and start a new run.

### Gated DeltaNet startup checks

`doctor`, `bench-train`, `train`, `smoke` and CUDA trials in `plan` share the GDN probe. Before loading model weights onto the GPU, Triton may need CPU time to compile candidate kernels. Progress messages show the probe phase and the parallel worker limit when available. Different precisions or shapes can trigger compilation even with a causal-conv1d wheel installed.

KAI estimates the CPU budget per process from CPU affinity, container quotas and local rank count. Set `--gdn-compile-workers 2` to cap it at two. Use `1` for serial compilation. Incompatible Triton runtimes also use the serial path. Parallel compilation covers distinct uncached candidates. GPU timings still run sequentially, followed by forward and backward checks.

### Cross-entropy preflight

Run `./kai doctor --check-ce` to compare native standard/chunked CE loss and gradients on every visible GPU. CUDA setup installs pinned Liger Kernel by default, using the active PyTorch/Triton environment. Rerun setup to add it to an older installation. Doctor probes fused CE when Liger and Triton are available; installation alone does not establish GPU kernel compatibility. Use `./kai doctor --check-ce --loss-backend fused` when fused is required and its failure must stop the check. Then use `./kai plan cpt --goal throughput --compare-fused` to measure which CE backend is fastest for the planned layouts.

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

Setup detects the actual GPU environment: driver CUDA compatibility from `nvidia-smi`, the compiler under `CUDA_HOME` / `CUDA_PATH` / `nvcc`, and the active Python/PyTorch. The supported pinned profiles are:

| Profile | CPython | PyTorch | Transformers | CUDA wheels |
| --- | --- | --- | --- | --- |
| `primary` | 3.11 / 3.12 | 2.12.0 | 5.27.1 | `cu126`, `cu130` |
| `legacy` | 3.10 | 2.11.0 | 5.20.2 | `cu128` |

Each profile also pins the dependent training libraries. The legacy profile is for compatible Python 3.10 images; it is not a request to downgrade packages in an existing primary environment. For a new primary installation, the driver must support CUDA 12.6 or newer; even if it reports CUDA 13, a matching installed CUDA 12.x toolkit (12.6+) selects `cu126`. The legacy CUDA build requires a driver supporting at least CUDA 12.8. Without a matching toolkit, setup chooses a supported wheel and warns that native compilation needs an appropriate toolkit.

**Legacy packed-kernel limit:** with Transformers 5.20.2, native packed FlashAttention and native packed GDN adapters are unavailable. Automatic packed execution uses the existing segmented implementation; explicitly requiring `--varlen-attention native` or `--varlen-gdn native` fails clearly. Ordinary (non-packed) GDN and attention still use the regular hardware capability checks. A package import or a compatible dependency profile alone does not certify CUDA performance.

**Prebuilt PyTorch / JupyterLab image:** use the same one-line setup. KAI checks the actual image, not a template name or mutable `latest` tag. A matching CPython/Torch/CUDA profile and a small arithmetic check on each visible GPU allow setup to create a checkout-local overlay retaining the image's Torch and native libraries, installing only missing/mismatched training dependencies. The image's package directories are not modified. Auto mode first preserves a compatible existing `.venv`, otherwise reuses a compatible image, and finally falls back to a new independent primary Python 3.12 environment. An incompatible existing `.venv` is never silently replaced.

- Require reuse without downloading a different Torch: `bash training/setup-uv.sh --reuse-image`. This fails rather than falling back. For Python 3.10.12 / PyTorch 2.11.0+cu128, this automatically selects `legacy`; add `--skip-kernels` to skip GPU kernel setup.
- Force an independent environment: `bash training/setup-uv.sh --no-reuse-image`; add `--profile legacy` for an independent Python 3.10 installation or `--profile primary` for the primary stack.
- Force a CUDA wheel: `bash training/setup-uv.sh --cuda-backend cu126`, `--cuda-backend cu128` or `--cuda-backend cu130`. The requested wheel selects its profile; a conflicting explicit profile or unsupported driver is rejected.
- If Jupyter's kernel is different from the shell Python, explicitly inspect it in a notebook cell:

  ```python
  import sys, subprocess
  subprocess.run(["bash", "training/setup-uv.sh", "--image-python", sys.executable], check=True)
  ```

  Then use `%load_ext training.notebook` and `%kai doctor`; the relay uses the checkout `.venv`. In a terminal, activate it with `source .venv/bin/activate`.

- **Old or broken `.venv`:** deactivate the old environment first, then use `mv .venv .venv-old` (the destination must not exist) to retain it. To reuse the image, return to the original Python environment and run `bash training/setup-uv.sh --reuse-image`.
- **Prebuild causal-conv1d first:** `bash training/setup-uv.sh --skip-kernels` prepares the selected pinned CUDA environment without GPU kernel installation. With a compatible toolkit/compiler, run `.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse`; then rerun setup with `--causal-wheel PATH_TO_WHEEL`. A runtime-only image may run PyTorch without `nvcc` but cannot compile native extensions.
- **Portable wheel:** keep the exported `.whl.json` alongside the wheel. The pinned source builds several architectures according to the actual toolkit (not only the build GPU); when `cuobjdump` is available, the manifest records the compiled generic CUDA cubins. Setup checks those against visible targets and executes a tiny CUDA forward/backward/cache-update convolution. CUDA binary compatibility within a major architecture is not universal across GPU generations; an older CUDA toolkit may omit newer GPU architectures. A wheel without recorded architecture evidence is not assumed portable just because its Torch ABI matches. Run `./kai doctor` on any new target.
- **Explicit compatible external setup:** after intentionally activating another CUDA environment, `./kai setup` uses that environment's pip to install training packages while preserving its existing Torch. The automated overlay above is normally safer; it does not modify the source environment.
- **CPU-only development:** run `bash training/setup-uv.sh --cpu`, activate `.venv`, and use `./kai --help` or the offline tests. `./kai doctor` normally requires a GPU.

GPU training uses native PyTorch SDPA for full attention. See [CUDA training acceleration](../attention.md) for the required Gated DeltaNet packages and how to reuse a prebuilt wheel. The checkout is the command-line application; no editable package install is needed.

Use `./kai` for new runs. Previously prepared datasets and checkpoints stay on disk. Use the same dependency profile and compatible training settings for exact continuation; changing profiles does not guarantee an exact optimizer resume.

### Gated DeltaNet startup checks

`doctor`, `bench-train`, `train`, `smoke` and CUDA trials in `plan` share the GDN probe. Before loading model weights onto the GPU, Triton may need CPU time to compile candidate kernels. Progress messages show the probe phase and the parallel worker limit when available. Different precisions or shapes can trigger compilation even with a causal-conv1d wheel installed.

KAI shares the available CPU affinity/cgroup quota, RAM/cgroup headroom and CPU compilation budget across local ranks and concurrent Verify lanes. Set `--gdn-compile-workers N` to cap the per-path worker count; use `1` for serial compilation. Inductor auto uses the same resource budget unless `TORCHINDUCTOR_COMPILE_THREADS` is explicitly set, and native builds select `MAX_JOBS` automatically. Incompatible Triton runtimes also use the serial path. Parallel compilation covers distinct uncached candidates. GPU timings still run sequentially, followed by forward and backward checks.

### Cross-entropy preflight

Run `./kai doctor --check-ce` to compare native standard/chunked CE loss and gradients on every visible GPU. CUDA setup installs pinned Liger Kernel by default, using the active PyTorch/Triton environment. Rerun setup to add it to an older installation. Doctor probes fused CE when Liger and Triton are available; installation alone does not establish GPU kernel compatibility. Use `./kai doctor --check-ce --loss-backend fused` when fused is required and its failure must stop the check. Then use `./kai plan cpt --goal throughput --compare-fused` to measure which CE backend is fastest for the planned layouts.

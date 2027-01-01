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

Setup detects the actual GPU environment, including the driver CUDA compatibility reported by `nvidia-smi`, the compiler located through `CUDA_HOME` / `CUDA_PATH` / `nvcc`, and the active Python/PyTorch. The pinned KAI wheel builds are CUDA 12.6 (`cu126`) and CUDA 13.0 (`cu130`); CUDA 13 is not required. If the driver supports CUDA 13 but the installed toolkit is CUDA 12.6–12.x, a new build prefers `cu126`. Without a matching toolkit, setup chooses the compatible published wheel from the driver and warns that native source compilation needs a toolkit. A driver reporting 12.5 or older is insufficient. [Official PyTorch 2.12.0 wheel matrix](https://pytorch.org/get-started/previous-versions/#v2120)

**Prebuilt PyTorch / JupyterLab image:** use the same one-line setup. It checks the actual image, not the template name or its mutable `latest` tag. If the active CPython is 3.11 or 3.12 and PyTorch matches the exact pinned release and supported CUDA build, including a small arithmetic operation on each visible CUDA device, KAI creates a local overlay with the original Torch and native libraries, and installs only missing/mismatched pinned training dependencies into `.venv`. The image's package directories are not modified. Otherwise, setup explains why it cannot reuse the image and creates the standard independent Python 3.12 environment instead. An incompatible *existing* `.venv` is never silently replaced.

- Require reuse without downloading a different Torch: `bash training/setup-uv.sh --reuse-image`.
- Force an independent environment: `bash training/setup-uv.sh --no-reuse-image`.
- Force the CUDA wheel family: `bash training/setup-uv.sh --cuda-backend cu126` or `--cuda-backend cu130`. A driver that cannot support the chosen wheel is rejected.
- If Jupyter's kernel is different from the shell Python, explicitly inspect it in a notebook cell:

  ```python
  import sys, subprocess
  subprocess.run(["bash", "training/setup-uv.sh", "--image-python", sys.executable], check=True)
  ```

  Then use `%load_ext training.notebook` and `%kai doctor`; the relay uses the checkout `.venv`. In a terminal, activate it with `source .venv/bin/activate`.

- **Old or broken `.venv`:** use `mv .venv .venv-old` to retain the old environment before intentionally starting another installation.
- **Prebuild causal-conv1d first:** `bash training/setup-uv.sh --skip-kernels` prepares the selected pinned CUDA environment without GPU kernel installation. With a compatible toolkit/compiler, run `.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse`; then rerun setup with `--causal-wheel PATH_TO_WHEEL`. A runtime-only image may run PyTorch without `nvcc` but cannot compile native extensions.
- **Portable wheel:** keep the exported `.whl.json` alongside the wheel. The pinned source builds several architectures according to the actual toolkit (not only the build GPU); when `cuobjdump` is available, the manifest records the compiled generic CUDA cubins. Setup checks those against visible targets and executes a tiny CUDA forward/backward/cache-update convolution. CUDA binary compatibility within a major architecture is not universal across GPU generations; an older CUDA toolkit may omit newer GPU architectures. A wheel without recorded architecture evidence is not assumed portable just because its Torch ABI matches. Run `./kai doctor` on any new target.
- **Explicit legacy external setup:** after intentionally activating another CUDA environment, `./kai setup` uses that environment's pip to install training packages while preserving its existing Torch. The automated overlay above is normally safer; it does not modify the source environment.
- **CPU-only development:** run `bash training/setup-uv.sh --cpu`, activate `.venv`, and use `./kai --help` or the offline tests. `./kai doctor` normally requires a GPU.

GPU training uses native PyTorch SDPA for full attention. See [CUDA training acceleration](../attention.md) for the required Gated DeltaNet packages and how to reuse a prebuilt wheel. The checkout is the command-line application; no editable package install is needed.

Use `./kai` for new runs. Previously prepared datasets and checkpoints stay on disk; use the original checkout for them or prepare a new dataset and start a new run.

### Gated DeltaNet startup checks

`doctor`, `bench-train`, `train`, `smoke` and CUDA trials in `plan` share the GDN probe. Before loading model weights onto the GPU, Triton may need CPU time to compile candidate kernels. Progress messages show the probe phase and the parallel worker limit when available. Different precisions or shapes can trigger compilation even with a causal-conv1d wheel installed.

KAI shares the available CPU affinity/cgroup quota, RAM/cgroup headroom and CPU compilation budget across local ranks and concurrent Verify lanes. Set `--gdn-compile-workers N` to cap the per-path worker count; use `1` for serial compilation. Inductor auto uses the same resource budget unless `TORCHINDUCTOR_COMPILE_THREADS` is explicitly set, and native builds select `MAX_JOBS` automatically. Incompatible Triton runtimes also use the serial path. Parallel compilation covers distinct uncached candidates. GPU timings still run sequentially, followed by forward and backward checks.

### Cross-entropy preflight

Run `./kai doctor --check-ce` to compare native standard/chunked CE loss and gradients on every visible GPU. CUDA setup installs pinned Liger Kernel by default, using the active PyTorch/Triton environment. Rerun setup to add it to an older installation. Doctor probes fused CE when Liger and Triton are available; installation alone does not establish GPU kernel compatibility. Use `./kai doctor --check-ce --loss-backend fused` when fused is required and its failure must stop the check. Then use `./kai plan cpt --goal throughput --compare-fused` to measure which CE backend is fastest for the planned layouts.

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

### Environment selection

Setup detects the actual GPU environment: driver CUDA compatibility from `nvidia-smi`, the compiler under `CUDA_HOME` / `CUDA_PATH` / `nvcc`, and the active Python/PyTorch. The supported pinned profiles are:

| Profile | CPython | PyTorch | Transformers | CUDA wheels |
| --- | --- | --- | --- | --- |
| `primary` | 3.11 / 3.12 | 2.12.0 | 5.27.1 | `cu126`, `cu130` |
| `legacy` | 3.10 | 2.11.0 | 5.20.2 | `cu128` |

Each profile also pins the dependent training libraries. The legacy profile is for compatible Python 3.10 images; it is not a request to downgrade packages in an existing primary environment. For a new primary installation, the driver must support CUDA 12.6 or newer; even if it reports CUDA 13, a matching installed CUDA 12.x toolkit (12.6+) selects `cu126`. The legacy CUDA build requires a driver supporting at least CUDA 12.8. Without a matching toolkit, setup chooses a supported wheel and warns that native compilation needs an appropriate toolkit.

**Legacy packed-kernel limit:** with Transformers 5.20.2, native packed FlashAttention and native packed GDN adapters are unavailable. Automatic packed execution uses the existing segmented implementation; explicitly requiring `--varlen-attention native` or `--varlen-gdn native` fails clearly. Ordinary (non-packed) GDN and attention still use the regular hardware capability checks. A package import or a compatible dependency profile alone does not certify CUDA performance.

**Prebuilt PyTorch / JupyterLab image:** KAI checks the actual image, not a template name or mutable `latest` tag. A matching CPython/Torch/CUDA profile and a small arithmetic check on each visible GPU allow setup to create a checkout-local overlay retaining the image's Torch and native libraries, installing only missing or mismatched training dependencies. The image's package directories are not modified.

- **Auto (default):** preserve a compatible existing `.venv`, otherwise reuse a compatible image, and finally fall back to an independent primary Python 3.12 environment unless another profile/backend was selected. In auto mode, an available compatible toolkit can influence the selected CUDA wheel family. An incompatible existing `.venv` is never silently replaced.
- **Strict reuse:** `bash training/setup-uv.sh --reuse-image` requires a compatible image-backed environment or creates an overlay from a compatible image. It fails rather than falling back to installing different Torch. Python 3.10 (including 3.10.12) / PyTorch 2.11.0+cu128 automatically selects `legacy`. Other dependencies may still be downloaded and native packages may still need compilation. Strict mode preserves a compatible image even if the installed toolkit targets a different CUDA build; use a matching compiler or prebuilt wheel.
- **Independent environment:** `bash training/setup-uv.sh --no-reuse-image`. Move an existing image-backed `.venv` aside first. Add `--profile legacy` for an independent Python 3.10 installation or `--profile primary` for the primary stack.
- **Explicit overrides:** `--profile primary` / `--profile legacy` and `--cuda-backend cu126` / `cu128` / `cu130` apply to every README installation route. The requested wheel selects its profile; a conflicting explicit profile or unsupported driver is rejected.
- **Jupyter:** run setup from the image's original Python environment. If the Jupyter kernel is different from the shell Python, pass its interpreter when creating the overlay:

  ```python
  import sys, subprocess
  subprocess.run(["bash", "training/setup-uv.sh", "--image-python", sys.executable], check=True)
  ```

  Add `--reuse-image` to require reuse. Then use `%load_ext training.notebook` and `%kai doctor`; the relay uses the checkout `.venv`. In a terminal, activate it with `source .venv/bin/activate`.

- **Old or broken `.venv`:** stop jobs using the old environment, deactivate it if active, and keep it as a backup rather than deleting it:

  ```bash
  mv -T -n -- .venv .venv-old
  ```

  Strict reuse refuses an isolated `.venv` even when Torch matches, and also rejects incompatible or broken image-backed environments. If `.venv-old` already exists, choose another unused name; the command will not overwrite or nest it. Return to the image's original Python before retrying strict reuse. Do not rename the new overlay between C's two setup steps.

- **Explicit compatible external setup:** after intentionally activating another CUDA environment, `./kai setup` uses that environment's pip to install training packages while preserving its existing Torch. The automated overlay is normally safer; it does not modify the source environment.
- **CPU-only development:** run `bash training/setup-uv.sh --cpu`, activate `.venv`, and use `./kai --help` or the offline tests. `./kai doctor` normally requires a GPU.

### Wheel installation and export

Follow the [three install routes in the README](../../README.md#1-install-the-environment).

- **A (prebuilt wheel):** the target wheel must match the platform, Python ABI, PyTorch build, CUDA build and C++ ABI; primary and legacy wheels are not interchangeable. A glob must match exactly one wheel, otherwise specify its filename. KAI-exported wheels can be renamed and installed from read-only storage: setup inspects the archive and stages it under a temporary installer filename. Keep the matching `.whl.json` alongside the wheel for checksum and architecture evidence.
- **B (direct installation):** setup installs required CUDA packages including pinned Liger Kernel and detects compatible optional FlashAttention backends. If a compatible causal-conv1d wheel is unavailable, setup compiles from source with local `nvcc`. Strict reuse does not bypass the compiler requirement; if the image lacks a suitable compiler, use A.
- **C (prebuild):** `--skip-kernels` prepares the selected pinned CUDA environment without installing or compiling GPU kernels. After checking the native toolchain below, build with the prepared interpreter:

  ```bash
  .venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse
  ```

  Rerun setup with `--causal-wheel` pointing to the exported wheel, using the same `.venv`, profile, backend and image-reuse policy. This installs the remaining packages without rebuilding causal-conv1d. The builder selects a useful compiler pool from available CPU cores, RAM and container limits; override with `--jobs N` or `MAX_JOBS=N` if needed. See [CPU compilation policy](../attention.md#cpu-compilation-and-workers). On an image-backed overlay, the wheel builder uses the prepared interpreter and constrains the original Torch/native stack; do not replace it with a separate system or notebook Python.

- **Portable wheel:** save both the `.whl` and matching `.whl.json` on persistent storage. The pinned source builds several architectures according to the actual toolkit (not only the build GPU); when `cuobjdump` is available, the manifest records compiled generic CUDA cubins. Setup checks those against visible targets and executes a tiny CUDA forward/backward/cache-update convolution. CUDA binary compatibility within a major architecture is not universal across GPU generations; older toolkits may omit newer GPU architectures. A wheel without recorded architecture evidence is not assumed portable just because its Torch ABI matches. Run `./kai doctor` on any new target.

**FlashAttention 2/3 persistent wheels:** automatic source compilation first exports a native wheel and JSON manifest to the checkout `wheelhouse/`, then installs that very wheel. A later setup reuses an exact match before considering a published wheel or new compilation. To prebuild without installing:

```bash
.venv/bin/python -m training.build_flash_attention_wheel --backend fa2 --output wheelhouse
# Use --backend fa3 for an eligible Hopper GPU.
```

Keep the original filename and matching `.whl.json` together. The exporter records the exact Torch release/build, CUDA version, C++ ABI, CPython ABI/patch, native wheel tags, target architecture set, pinned source, nvcc, SHA-256 and actual cubins when cuobjdump is available. Unknown cubin coverage is not GPU certification; setup runs a small target forward/backward check after installation. An already installed FlashAttention package with no saved wheel is not recovered as a wheel; explicitly prebuild to create one. Use `--flash-wheel PATH_TO_WHEEL` (also with `--causal-wheel`) to install exactly one KAI FA2/3 export and matching manifest. Setup resolves its backend from native METADATA, validates its SHA-256, exact ABI and target architecture, stages unchanged bytes, and verifies actual GPU forward/backward. An incompatible or failed explicit wheel fails setup without building or choosing another FlashAttention backend. Omit the explicit option for automatic selection. Set `--flash-wheelhouse DIR` on setup to choose a different FlashAttention-only cache/output while other dependencies install normally. Existing `./kai setup --wheelhouse DIR` remains fully offline and needs every required wheel. Source builds use the same Ninja discovery/repair and CPU/RAM controls; FA4 stays binary-only. No failed build is automatically retried.

**For all three routes:** if one required CUDA package fails, setup still attempts the independent packages and reports each as READY, FAILED or SKIPPED. A failing causal-conv1d build does not stop FLA or Liger installation. Successful packages remain installed; setup exits nonzero until every required package passes its applicable checks.

### CUDA Toolkit

A source build needs a real CUDA toolkit with a compatible `nvcc` and C++ compiler. The CUDA version in `nvidia-smi` is driver compatibility, not proof that the local toolkit is installed. Check the actual prepared environment before compiling:

```bash
nvidia-smi
command -v nvcc && nvcc --version
.venv/bin/python -c 'import torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)'
```

Use a toolkit matching the prepared PyTorch CUDA build (`cu126`: CUDA 12.6, `cu128`: CUDA 12.8, `cu130`: CUDA 13.0). The compiler check requires the same CUDA major version and at least the PyTorch CUDA minor version. Point `CUDA_HOME` to the actual installed toolkit when necessary. Auto setup can choose the wheel family to fit the compiler; strict image reuse instead preserves the compatible image build. A runtime-only image may pass PyTorch checks and still be unable to compile; use a matching prebuilt wheel instead if you cannot install a compatible compiler.

Use the native toolchain Doctor before building:

```bash
./kai doctor --toolchain
./kai doctor --toolchain --compile-probe
```

The second command also checks development headers and linking using a tiny bounded compile, never executing GPU code. The diagnostic does not install or modify OS packages, and can run before GPU kernels are installed. A compatible `nvcc` version or passing compile probe does not establish PyTorch extension ABI or GPU execution compatibility; complete setup and run normal Doctor. Use a patched Python release with safe tar extraction support; do not disable the extraction protection.

**Missing `nvcc` on Ubuntu 22.04 x86_64?** Install the versioned, Toolkit-only package from NVIDIA, not the distribution's unversioned `nvidia-cuda-toolkit` (which may select a different CUDA version). Configure the NVIDIA repository once (skip the first two lines if it is already configured):

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

Choose **one** of the following blocks according to the prepared environment's `torch.version.cuda`, not the CUDA version reported by the driver. On a managed or preinstalled image, check held packages and simulate the selected installation first (example for CUDA 12.8; use the corresponding package for other versions):

```bash
apt-mark showhold
apt-get -s install cuda-toolkit-12-8 build-essential
```

The full Toolkit installation below is only for environments without package conflicts. A platform may hold runtime libraries such as cuBLAS, cuDNN or NCCL at an older patch version. If the simulated installation reports unsatisfied dependencies or proposes changing protected runtime components, stop; do not remove the holds, force upgrades or downgrade the platform libraries. Ask the administrator for compiler/development packages compatible with that image's installed runtime, or use a matching prebuilt wheel (A).

If the full Toolkit conflicts with existing runtime packages, inspect the Ubuntu troubleshooting hints printed when a toolchain check fails. They propose a read-only apt simulation for compiler/development components and derive candidate pins from installed runtime versions. Review the generated `apt-cache policy` and `apt-get -s ... --no-install-recommends --no-remove` commands. A safe simulation must show zero upgrades and removals (including dependencies or downgrades); the proposed versions must actually be available. Do not treat that plan as a completed installation or successful build.

**CUDA 12.8 (legacy PyTorch 2.11.0+cu128)**

```bash
sudo apt-get install cuda-toolkit-12-8 build-essential
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 12.6 (primary PyTorch 2.12.0+cu126)**

```bash
sudo apt-get install cuda-toolkit-12-6 build-essential
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 13.0 (primary PyTorch 2.12.0+cu130)**

```bash
sudo apt-get install cuda-toolkit-13-0 build-essential
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

These versioned Toolkit packages do not include the NVIDIA driver and do not replace the image's PyTorch. Do not install the driver-inclusive `cuda` package for this purpose. Run the build in the same shell as the exports (separate notebook shell commands do not inherit each other's exports). If you lack admin access, use a compatible prebuilt wheel or ask your administrator to install the Toolkit. For other distributions, see NVIDIA's official installation guides for [CUDA 12.6](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-linux/index.html), [CUDA 12.8](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-installation-guide-linux/index.html), and [CUDA 13.0](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-installation-guide-linux/index.html).

### Environment verification

In Bash, activate the prepared environment once per shell. If notebook commands run in separate shells, use `.venv/bin/python` explicitly.

In Jupyter/Kaggle, from the KAI checkout, run `%load_ext training.notebook` once per kernel, then use `%kai doctor` or `%kai verify cpt --kai` in a cell. The same CLI arguments apply, with live logs replaced by the final report on success. See the [notebook CLI instructions](../reference/cli-reference.md#train).

If you run Doctor, `GPU environment checks passed` confirms the preflight. To require working Gated DeltaNet acceleration:

```bash
./kai doctor --require-gdn-kernels
```

For a portable training acceptance check on another GPU machine, run:

```bash
./kai doctor --gpu-smoke --output gpu-smoke.json
```

This runs the environment preflight plus a tiny locally constructed Qwen3.5 forward/backward/optimizer update and checkpoint save/load/resume parity on every visible GPU. It does not download model weights, read datasets, use API keys, or access the network. Add `--check-ce` to include CE backend parity, or use `--gpu-smoke tiny` to skip the resume check. The command exits nonzero on failure and atomically writes the JSON report, including failed checks.

Run the isolated hardware regression suite on the target GPU host separately from the smoke check:

```bash
./kai doctor --gpu-tests --json gpu-tests.json
```

It uses small local fixtures rather than model-weight downloads or a training dataset. Doctor GPU tests and Verify attempt their compatible default checks without a total time limit. Select only the relevant groups (for example, `--gpu-tests transfer ce parallel`), or set `--budget-seconds N` when you explicitly need a total limit. The independent `--timeout N` watchdog stops workers without new progress (default 900 seconds). A `partial` result means some checks were skipped; it is **not** full GPU validation. Failures, timeouts, or no passed check exit nonzero. For matched loss/gradient, peak VRAM and throughput comparisons of the actual execution options, use `./kai verify cpt --json verify.json` (execution groups by default; `--checks parallel` is opt-in for distributed strategy comparisons). See the [Verify reference](../reference/cli-reference.md#verify).

The acceptance tool itself can be self-tested on CPU:

```bash
./kai doctor --device cpu --gpu-smoke --output cpu-smoke.json
```

GPU training uses native PyTorch SDPA for full attention. See [CUDA training acceleration](../attention.md) for the required Gated DeltaNet packages and how to reuse a prebuilt wheel. The checkout is the command-line application; no editable package install is needed.

Use `./kai` for new runs. Previously prepared datasets and checkpoints stay on disk. Use the same dependency profile and compatible training settings for exact continuation; changing profiles does not guarantee an exact optimizer resume.

### Gated DeltaNet startup checks

`doctor`, `bench-train`, `train`, `smoke` and CUDA trials in `plan` share the GDN probe. Before loading model weights onto the GPU, Triton may need CPU time to compile candidate kernels. Progress messages show the probe phase and the parallel worker limit when available. Different precisions or shapes can trigger compilation even with a causal-conv1d wheel installed.

KAI shares the available CPU affinity/cgroup quota, RAM/cgroup headroom and CPU compilation budget across local ranks and concurrent Verify lanes. Set `--gdn-compile-workers N` to cap the per-path worker count; use `1` for serial compilation. Inductor auto uses the same resource budget unless `TORCHINDUCTOR_COMPILE_THREADS` is explicitly set, and native builds select `MAX_JOBS` automatically. Incompatible Triton runtimes also use the serial path. Parallel compilation covers distinct uncached candidates. GPU timings still run sequentially, followed by forward and backward checks.

### Cross-entropy preflight

Run `./kai doctor --check-ce` to compare native standard/chunked CE loss and gradients on every visible GPU. CUDA setup installs pinned Liger Kernel by default, using the active PyTorch/Triton environment. Rerun setup to add it to an older installation. Doctor probes fused CE when Liger and Triton are available; installation alone does not establish GPU kernel compatibility. Use `./kai doctor --check-ce --loss-backend fused` when fused is required and its failure must stop the check. Then use `./kai plan cpt --goal throughput --compare-fused` to measure which CE backend is fastest for the planned layouts.

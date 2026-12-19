# GPU Linux environment

[Home](../README.md) · **English** · [繁體中文](environment.zh-TW.md)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and make sure the host NVIDIA driver exposes your GPU (`nvidia-smi`). A preinstalled Python, PyTorch, or Docker environment is not required for the standard path.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements.txt
./kai doctor
```

GPU training uses native PyTorch SDPA for full attention. To add the optional Gated DeltaNet kernels or verify them with `doctor`, see [CUDA training acceleration](attention.md).

The root `requirements.txt` pins PyTorch and includes `training/requirements-sft.txt` for the pinned training libraries. The checkout is the command-line application itself; there is no editable package to install. Reactivate `.venv` in a new shell before calling `./kai`.

`auto` chooses a PyTorch backend from the driver. If it cannot see a GPU, it may install CPU-only PyTorch; Kai’s `doctor` refuses to train silently on CPU. If GPU detection selects a backend unavailable for this torch version, recreate the environment or run `uv pip install --reinstall-package torch --torch-backend=cu130 -r requirements.txt` **only if the driver supports CUDA 13.0**. See [uv’s PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) and the [official wheel matrix for PyTorch 2.12.0](https://pytorch.org/get-started/previous-versions/#v2120).

**Already have a working CUDA PyTorch installation?** In that environment, `./kai setup` uses its own Python/pip to install the training libraries without replacing its torch build. This alternative is for environments with pip already installed, not an extra step after `uv pip install`.

**CPU-only tests:** use `uv pip install --torch-backend=cpu -r requirements.txt`. No GPU training is implied by a passing CPU test.

# GPU Linux environment

[Home](../README.md) · **English** · [繁體中文](environment.zh-TW.md)

Install [uv as shown in the README](../README.md#1-set-up-the-environment), then run this from the Lai checkout in Bash. The host needs a visible NVIDIA GPU. Setup installs Python if needed. If no compatible causal-conv1d wheel is published, use a matching prebuilt wheel or install a CUDA toolkit with `nvcc` for the source build.

```bash
bash training/setup-uv.sh && source .venv/bin/activate && ./lai doctor
```

The script creates a local Python 3.12 environment and uses a published PyTorch wheel: CUDA 13.0 if `nvidia-smi` reports CUDA 13.0 or newer, or CUDA 12.6 if it reports CUDA 12.6–12.9. It does not fall back to a CPU build. If the driver reports CUDA 12.5 or older, update it first. [Official PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/#v2120)

- **Wrong Python:** `./lai doctor` prints the interpreter path. After activation it should be in `.venv/bin` and report Python 3.12. In a new shell, run `source .venv/bin/activate` again. If your notebook runs each command in its own shell, use `.venv/bin/python lai doctor` directly.
- **Old or broken `.venv`:** move it aside with `mv .venv .venv-old`, then rerun setup. Setup leaves the system Python and PyTorch alone.
- **Already have a separate CUDA environment?** Activate that environment and run `./lai setup` from the checkout to install the training libraries without replacing its PyTorch. This alternative requires Python 3.11 or newer and working pip; it is not an extra step after the standard uv setup.
- **CPU-only development:** run `bash training/setup-uv.sh --cpu`, activate `.venv`, and use `./lai --help` or the offline tests. `./lai doctor` still requires a GPU.

GPU training uses native PyTorch SDPA for full attention. See [CUDA training acceleration](attention.md) for the required Gated DeltaNet packages and how to reuse a prebuilt wheel. The checkout is the command-line application; no editable package install is needed.

Use `./lai` for new runs. Previously prepared datasets and checkpoints stay on disk; use the original checkout for them or prepare a new dataset and start a new run.

The first Gated DeltaNet probe can compile several Triton candidates even when the
causal-conv1d wheel is already installed. `./lai doctor` prepares cold candidates
in parallel using all CPU capacity available to the process, respecting CPU affinity
and visible container CPU quotas. It then times each candidate and checks gradients
as before. Use `./lai doctor --gdn-compile-workers 1` for serial compilation or pass
another worker count. If the parallel warm-up is
unavailable, doctor uses the normal serial path. This is not a CUDA speed test;
it does not make a single kernel compilation or GPU autotuning run in parallel.

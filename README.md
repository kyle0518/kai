# Kai

**Train a small language model for Taiwanese Traditional Chinese, then run it on a CPU.**

**English** · [繁體中文](README.zh-TW.md)

Kai takes you from licensed text or reviewed conversations to a fine-tuned Qwen3.5-2B text model. Prepare data, train on NVIDIA GPUs, compare checkpoints and export GGUF for llama.cpp. The repository provides the toolkit, not trained weights or a dataset.

## Quick start

On **Linux with an NVIDIA GPU**, activate a Python 3.12 environment with CUDA-enabled PyTorch. From a checkout:

```bash
./kai setup
./kai doctor
CUDA_VISIBLE_DEVICES=0 ./kai smoke --output runs/first-step
```

The first run downloads the pinned model and performs one real SFT update on synthetic examples. Look for `step: 1` in `runs/first-step/summary.json`. Use a new output directory for each run.

## Documentation

- [Data formats and preparation](docs/data-formats.md): TXT books, CPT documents, SFT conversations and verifiable RL tasks.
- [Training stages and CPU export](docs/training-stages.zh-TW.md): CPT, SFT, RL, QAT, evaluation, resume and GGUF.
- [Multi-GPU training](docs/multi-gpu.md): choose between two-GPU layer splitting and data parallelism.
- [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Architecture experiments](docs/architecture-lab.md)

Run `./kai --help` or `./kai train sft --help` for options. Use data you have permission to train on. Upstream models and tools retain their own licenses; this repository currently has no project-wide license grant.

# Kai

**Kai is a toolkit for adapting language models to Traditional Chinese as it is used in Taiwan.**

[![Training tests](https://github.com/kyle0518/kai/actions/workflows/training.yml/badge.svg?branch=main)](https://github.com/kyle0518/kai/actions/workflows/training.yml)　**English** · [繁體中文](README.zh-TW.md)

[Quick start](#quick-start) · [Train on your data](#train-on-your-data) · [Guides](#guides)

The default starting point is the **text backbone of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)**. Use your own books to adapt the model to a writing style, or reviewed conversations to teach it how to answer. Compare the result against the unchanged base model before exporting it to [llama.cpp](https://github.com/ggml-org/llama.cpp). This repository contains the tooling, not a pretrained Kai checkpoint or corpus.

![Kai workflow: prepare TXT or JSONL, train Qwen3.5-2B, then export GGUF for CPU inference](docs/assets/kai-workflow.svg)

## Quick start

On Linux, start with a visible NVIDIA GPU (`nvidia-smi`) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv creates the Python 3.12 environment and installs PyTorch for the detected backend.

```bash
git clone https://github.com/kyle0518/kai.git
cd kai
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements.txt
./kai doctor
CUDA_VISIBLE_DEVICES=0 ./kai smoke --output runs/first-step
```

`doctor` checks the active Python environment and runs a GPU backward pass. `smoke` downloads the pinned base model on first use, then takes one real training step on synthetic conversations. Check that `runs/first-step/summary.json` reports `step: 1`; the resumable weights are in `checkpoint.pt` beside it.

## Train on your data

For a first experiment, put your own UTF-8 books or articles in `private/books/`, one document per file. Keep at least two independent sources so Kai can hold one out for validation.

```bash
./kai clean --input private/books --output data/books.jsonl
./kai prepare cpt --input data/books.jsonl --output data/cpt \
  --license 'replace with your source, version and training permission'
./kai train cpt --data data/cpt --output runs/books --max-steps 10
```

This is a short continued-pretraining run, not an entire corpus pass. Working with conversations instead? Start with [the SFT example](docs/training-stages.zh-TW.md#sft): Kai supervises only the final assistant response, not the user's words or previous replies.

## Guides

For a custom CUDA build or an existing PyTorch environment, see [environment setup](docs/environment.md).

| I want to… | Start here |
| --- | --- |
| Prepare books, conversations or exact-answer tasks | [Data formats and splits](docs/data-formats.md) |
| Choose a stage, resume a run, or export and test GGUF | [Training and CPU export](docs/training-stages.zh-TW.md) |
| Fit the model across two GPUs or train faster with replicas | [Layer splitting vs. DDP](docs/multi-gpu.md) |
| Save a checkpoint before my GPU allocation ends | [Timed runs and private backups](docs/time-limits.md) |
| Compare a candidate with its base model | [Evaluation protocol](docs/stages/04-evaluation.md) |

For a command's exact options, run `./kai --help` or `./kai train sft --help`. See the [roadmap](ROADMAP.md) for planned work and the [changelog](CHANGELOG.md) for past changes.

**Licensing:** Use data you have permission to train on. Upstream models and tools retain their own licenses; this repository currently has no project-wide license grant.

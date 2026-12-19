# Kai

**Kai is a toolkit for adapting language models to Traditional Chinese as it is used in Taiwan.**

[![Training tests](https://github.com/kyle0518/kai/actions/workflows/training.yml/badge.svg?branch=main)](https://github.com/kyle0518/kai/actions/workflows/training.yml)　**English** · [繁體中文](README.zh-TW.md)

[Quick start](#quick-start) · [Guides](#guides)

The default starting point is the **text backbone of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)**. Use your own books to adapt the model to a writing style, or reviewed conversations to teach it how to answer. Compare the result against the unchanged base model before exporting it to [llama.cpp](https://github.com/ggml-org/llama.cpp). This repository contains the tooling, not a pretrained Kai checkpoint or corpus.

![Kai workflow: prepare TXT or JSONL, train Qwen3.5-2B, then export GGUF for CPU inference](docs/assets/kai-workflow.svg)

## Quick start

### 1. Set up the environment

On Linux, start with a visible NVIDIA GPU (`nvidia-smi`) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv creates the Python 3.12 environment and installs PyTorch for the detected backend.

```bash
git clone https://github.com/kyle0518/kai.git
cd kai
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements.txt
./kai doctor
```

### 2. Prepare your data

Create `data/zh-tw/raw/` and put at least two independent UTF-8 books or articles there, one `.txt` file each. From the repository root, run:

```bash
./kai clean --output data/books.jsonl
```

### 3. Train on your data

Split the cleaned corpus, then start continued pretraining. Replace the example license text with your data’s actual source, version, and training permission.

```bash
./kai prepare cpt --input data/books.jsonl --output data/cpt \
  --license 'replace with your source, version and training permission'
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/books --max-steps 10
```

If the model does not fit one GPU, see the [multi-GPU guide](docs/multi-gpu.md). To test the pipeline without your own data, run `./kai smoke --output runs/first-step` instead.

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

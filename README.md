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
./kai clean --output data/corpus.jsonl
```

Split the cleaned corpus. Replace the `--license` example with your data’s actual source, version, and training permission.

```bash
./kai prepare cpt --input data/corpus.jsonl --output data/cpt \
  --license 'replace with your source, version and training permission'
```

### 3. Train on your data

Start full-parameter continued pretraining (CPT) on your prepared split. This single-GPU command runs one full pass over the training split, with no step cap. Use a new output directory on persistent storage.

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt --epochs 1
```

| Option | How to set it |
| --- | --- |
| `--epochs` / `--max-steps` | One full pass by default. Add epochs to train longer. Leave the step cap unset unless you want a shorter run. |
| `--max-length` | CPT, SFT and QAT default to **2,048 tokens**. CPT splits longer documents into windows. For [conversation training](docs/training-stages.zh-TW.md#sft), this limit includes the history and the final answer. |
| `--batch-size` / `--gradient-accumulation` | Defaults: `1` window per GPU and `16` accumulated batches, about 32K supervised tokens per update on one GPU when windows are full. Under DDP, multiply by the number of GPUs. See `metrics.jsonl` for actual token counts. |
| `--optimizer` | Full training defaults to `adafactor`. Try `muon` or `adamw` if memory allows; see [optimizer settings](docs/optimizers.md). |
| `--learning-rate` | Full CPT defaults to `3e-4` as the Adafactor relative cap, or `2e-5` with Muon/AdamW. See [defaults by stage](docs/optimizers.md#learning-rate). |
| `--save-every` / `--resume` | Overwrite the rolling `checkpoint.pt` every 50 updates and at the end. To resume, pass the checkpoint and choose a new `--output` directory. |
| `--mtp` / `--no-mtp` | Off by default. Use `--mtp` to train the auxiliary prediction head; keep the same setting when resuming. See [MTP settings](docs/mtp.md). |
| `--nproc` | Use single-node DDP only if the full model and optimizer fit on each GPU. If they fit only across two GPUs, see [two-GPU layer splitting](docs/multi-gpu.md). |

Read `runs/cpt/metrics.jsonl` for progress and `runs/cpt/summary.json` for validation loss before and after training. For a fixed GPU allocation, see [timed runs and checkpoint backups](docs/time-limits.md).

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

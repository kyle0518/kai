# Kai

**Kai is a toolkit for adapting language models to Traditional Chinese as it is used in Taiwan.**

[![Training tests](https://github.com/kyle0518/kai/actions/workflows/training.yml/badge.svg?branch=main)](https://github.com/kyle0518/kai/actions/workflows/training.yml)　**English** · [繁體中文](README.zh-TW.md)

[Quick start](#quick-start) · [Loop Transformer](#loop) · [Detailed guides](#detailed-guides)

Kai’s primary model architecture is [LoopRes](#loop), a Loop Transformer built on the **text backbone of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)**. Use your own books to adapt the model to a writing style, or reviewed conversations to teach it how to answer. Compare the result against the unchanged base model. The dense baseline can be exported to [llama.cpp](https://github.com/ggml-org/llama.cpp) for quantized CPU deployment. This repository contains the tooling, not a pretrained Kai checkpoint or corpus.

![Kai workflow: prepare TXT or JSONL, train Qwen3.5-2B, then prepare it for quantized CPU deployment](docs/assets/kai-workflow.svg)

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

**Optional: back up to Hugging Face.** Create a private model repo, authenticate with write access, then set the destination once per shell:

```bash
hf auth login
export KAI_HF_REPO=OWNER/PRIVATE_MODEL_REPO
```

Completed CPT, SFT, RL and QAT runs back up their checkpoints to separate Hub folders by stage. Add `--no-hf-upload` to skip one run.

**Optional: monitor training in Weights & Biases.** Use an existing private W&B project:

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export KAI_WANDB_PROJECT=kai-training  # PROJECT
# export KAI_WANDB_ENTITY=YOUR_TEAM
```

Replace `kai-training` with your private project name.

**Continue the same W&B chart.** If your previous CPT run used W&B, install the package and sign in to the authorized account on the new machine, then resume with the same prepared split:

```bash
./kai train cpt --resume OWNER/PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-02 --epochs 2 --max-steps 200
```

To resume locally, replace the repo with `runs/cpt-01/checkpoint.pt`. Kai reads the original W&B project and run ID from the checkpoint. If the previous checkpoint is at step 100, training picks up at step 101 without rewriting points already logged. Use a new `--output` directory.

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

This quick start uses the dense baseline. For Kai’s [Loop Transformer](#loop), add `--architecture loopres`. The single-GPU command below runs full-parameter continued pretraining (CPT) for one pass over the training split, with no step cap. Use a new output directory on persistent storage.

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --model Qwen/Qwen3.5-2B \
  --data data/cpt --output runs/cpt --epochs 1
```

| Option | Default | How to change it |
| --- | --- | --- |
| `--model MODEL` | None; required for a fresh run | Pick a compatible Qwen3.5 Hub model or a local snapshot directory. Omit when continuing from a Kai checkpoint or a parent run. |
| `--revision REF` | Qwen3.5-2B example uses a pinned commit | For another Hub model, pass a commit, tag or branch. Kai records the exact commit. Omit for a local snapshot. |
| `--resume CHECKPOINT_OR_REPO` | Unset | `--resume runs/cpt/checkpoint.pt` or `--resume OWNER/PRIVATE_MODEL_REPO` resumes the **same stage and optimizer state** with the recorded model version. Use the original settings and a new `--output` directory. |
| `--init-full RUN_DIR` | Unset | `./kai train sft … --init-full runs/cpt` starts a **new stage** with the prior weights and recorded base revision, but a fresh optimizer. |
| `--epochs` | `1` full pass | `--epochs 2` runs two passes. |
| `--max-steps` | Unset (no step cap) | `--max-steps 2000` stops at 2,000 total optimizer updates or the epoch limit, whichever comes first. |
| `--max-length` | `2048` tokens | `--max-length 1024` uses shorter windows. For [SFT/QAT](docs/training-stages.md#sft), the limit includes the dialogue history and final answer. |
| `--attention-backend` | `auto` (SDPA on CUDA) | `--attention-backend eager` uses the reference full-attention path. See [CUDA training kernels](docs/attention.md) for optional DeltaNet acceleration. |
| `--batch-size` | `1` per GPU | `--batch-size 2` processes two windows at a time per GPU. |
| `--gradient-accumulation` | `16` batches | `--gradient-accumulation 32` doubles the number of batches per update without raising `--batch-size`. |
| `--optimizer` | `adafactor` for full training | `--optimizer muon` or `--optimizer adamw`. See [optimizer settings](docs/optimizers.md). |
| `--learning-rate` | CPT: `3e-4` Adafactor relative cap, `2e-5` Muon/AdamW | `--optimizer adamw --learning-rate 1e-5` overrides the AdamW rate. See [defaults by stage](docs/optimizers.md#learning-rate). |
| `--save-every` | `50` optimizer updates | `--save-every 100` writes the rolling checkpoint every 100 updates. The run still saves at the end. |
| `--mtp` / `--no-mtp` | Off (`--no-mtp`) | Add `--mtp` to also predict the token two positions ahead, or `--no-mtp` to explicitly keep it off. [MTP settings](docs/mtp.md). |
| `--mtp-weight` | `0.3` when MTP is on | `--mtp --mtp-weight 0.1` reduces the auxiliary loss weight. |
| `--split-model` | Off; training uses one GPU | Add `--split-model` to spread one full model over the first two visible GPUs when it does not fit on one. |
| `--nproc` | Unset (no DDP) | Add `--nproc 2` to use one complete replica per GPU for higher throughput. Do not combine with `--split-model`. See [multi-GPU options](docs/multi-gpu.md). |
| `--hf-repo` | `KAI_HF_REPO` if set; otherwise no uploads | `--hf-repo OWNER/PRIVATE_MODEL_REPO` enables the final backup and overrides the shell setting. |
| `--wandb-project PROJECT` | `KAI_WANDB_PROJECT` if set; otherwise no tracking for a fresh run | `--wandb-project kai-training` enables monitoring. `--resume` reuses the recorded W&B run. |
| `--time-limit` | Unset (no timer) | `--time-limit 4h` starts the clock at launch and backs up before time runs out. Requires a private repo via `KAI_HF_REPO` or `--hf-repo`. See [timed runs](docs/time-limits.md). |
| `--upload-buffer` | With a timer, the smaller of 15 minutes and 20% of the time limit | `--upload-buffer 20m` reserves 20 minutes for saving and uploading. |

With full CPT windows, the default batch and accumulation give about 32K supervised tokens per update on one GPU. With DDP, multiply by the number of GPUs. Actual counts appear in `metrics.jsonl`.

Read `runs/cpt/metrics.jsonl` for progress and `runs/cpt/summary.json` for validation loss before and after training.

#### Resume from your Hugging Face repo

On the first run, pass `--model` for the original Qwen weights and `--hf-repo OWNER/PRIVATE_MODEL_REPO` for backups. On another machine, check out the same Kai Git revision, supply the same data and run `hf auth login`:

```bash
./kai train cpt --resume OWNER/PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-resumed --epochs 2 --max-steps 200
```

Kai downloads the latest checkpoint for this stage, restores the saved architecture, optimizer and step, and updates `kai-checkpoints/cpt/latest/cpt-checkpoint.pt` in the same private repo on completion or a timed pause. Old versions remain accessible by the commit from the backup receipt. Only checkpoints are uploaded; manage data and code separately. An optimizer-step limit is cumulative. Reuse the same `--init-full` or `--init-adapter` if the run had a parent. [Details and rollback](docs/time-limits.md#retry-or-resume)

#### Start SFT after finishing CPT

If CPT is complete and you want to start SFT rather than resume CPT, prepare `data/sft` and pass the completed CPT output directory to `--init-full`:

```bash
./kai train sft --data data/sft --init-full runs/cpt-02 \
  --output runs/sft-01 --epochs 1
```

SFT inherits the CPT weights and architecture but starts with a new optimizer and, if enabled, a new W&B run. When switching machines, keep the CPT directory’s `checkpoint.pt`, `run.json` and `summary.json`; automatic Hub backup only uploads the checkpoint.

<a id="loop"></a>
## Loop Transformer: LoopRes

Use `--architecture loopres` to train the 2B [LoopRes architecture](https://arxiv.org/html/2611.31094#A1): the first six layers run once, layers 6–17 run three times with shared weights, and the final six run once. The middle two blocks use attention residuals with learned loop-aware keys and a one-previous-round window. Each token executes 48 layer passes.

```bash
./kai train sft --model Qwen/Qwen3.5-2B-Base \
  --revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c \
  --data data/sft --output runs/sft-loopres --architecture loopres
```

Use a prepared dialogue split. If you start with CPT instead, pass `--architecture loopres` to CPT, then use `--init-full` in SFT to inherit the architecture. Exact resumes need the matching checkout and LoopRes settings. The command starts from the selected Qwen weights and does not load a third-party LoopRes checkpoint automatically.

This path supports full-weight CPT/SFT and unquantized evaluation on CPU/CUDA. RL, quantized export, TPU, MTP, and two-device layer splitting are not supported for LoopRes. Kai reproduces the architecture in PyTorch, not the paper's tuned kernels, datasets, or scores.

<a id="guides"></a>
## Detailed guides

| Topic | Details |
| --- | --- |
| Environment | [GPU Linux, uv and CUDA wheels](docs/environment.md) |
| Data | [Text cleanup, conversation format and train/validation splits](docs/data-formats.md) |
| Training stages | [CPT](docs/training-stages.md#cpt) · [SFT](docs/training-stages.md#sft) · [RL](docs/training-stages.md#rl) · [QAT](docs/training-stages.md#qat) |
| GPU selection | [Single card, model splitting and DDP](docs/multi-gpu.md) |
| CUDA acceleration | [SDPA and optional FLA kernels](docs/attention.md) |
| Optimizer and learning rate | [Defaults by stage, Adafactor, AdamW and Muon](docs/optimizers.md) |
| Loop Transformer | [Shared layers and stage transfer](docs/architecture-lab.md) |
| Optional auxiliary training | [MTP flags, weight and checkpoint compatibility](docs/mtp.md) |
| Checkpoints | [Private Hub backup, time limits, retry and restore](docs/time-limits.md) |
| Training monitoring | [Weights & Biases setup and resuming a run](docs/wandb.md) |
| Evaluation and deployment | [Evaluation protocol](docs/stages/04-evaluation.md) · [Quantized deployment and CPU validation](docs/training-stages.md#cpu) |

For a command's exact options, run `./kai --help` or `./kai train sft --help`. See the [roadmap](ROADMAP.en.md) for planned work.

**Licensing:** Use data you have permission to train on. Upstream models and tools retain their own licenses; this repository currently has no project-wide license grant.

# Kai

**Kai is a toolkit for adapting language models to Traditional Chinese as it is used in Taiwan.**

[![Training tests](https://github.com/kyle0518/kai/actions/workflows/training.yml/badge.svg?branch=main)](https://github.com/kyle0518/kai/actions/workflows/training.yml)　**English** · [繁體中文](README.zh-TW.md)

[Quick start](#quick-start) · [Loop Transformer](#loop) · [Detailed guides](#detailed-guides)

The examples use the **text backbone of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)**. Use your own books to adapt the model to a writing style, or reviewed conversations to teach it how to answer. Compare the result against the unchanged base model before exporting it to [llama.cpp](https://github.com/ggml-org/llama.cpp). This repository contains the tooling, not a pretrained Kai checkpoint or corpus.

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

Successful CPT, SFT, RL and QAT runs then back up their final checkpoints to separate Hub folders by stage. Signing in alone never uploads anything. Add `--no-hf-upload` to skip one run.

**Optional: monitor training in Weights & Biases.** Use an existing private W&B project:

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export KAI_WANDB_PROJECT=kai-training  # PROJECT
# export KAI_WANDB_ENTITY=YOUR_TEAM
```

Replace the example project name with yours. Login alone does not enable monitoring. [Monitor and resume a W&B run](docs/wandb.md).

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
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --model Qwen/Qwen3.5-2B \
  --data data/cpt --output runs/cpt --epochs 1
```

| Option | Default | How to change it |
| --- | --- | --- |
| `--model MODEL` | None; required for a fresh run | Pick a compatible Qwen3.5 Hub model or a local snapshot directory. Omit when continuing from a Kai checkpoint or a parent run. |
| `--revision REF` | Qwen3.5-2B example uses a pinned commit | For another Hub model, pass a commit, tag or branch. Kai records the exact commit. Omit for a local snapshot. |
| `--resume CHECKPOINT` | Unset | `--resume runs/cpt/checkpoint.pt` resumes the **same stage and optimizer state** with the recorded model version. Use the original settings and a new `--output` directory. |
| `--init-full RUN_DIR` | Unset | `./kai train sft … --init-full runs/cpt` starts a **new stage** with the prior weights and recorded base revision, but a fresh optimizer. |
| `--epochs` | `1` full pass | `--epochs 2` runs two passes. |
| `--max-steps` | Unset (no step cap) | `--max-steps 2000` stops at 2,000 total optimizer updates or the epoch limit, whichever comes first. |
| `--max-length` | `2048` tokens | `--max-length 1024` uses shorter windows. For [SFT/QAT](docs/training-stages.zh-TW.md#sft), the limit includes the dialogue history and final answer. |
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

#### Restore a checkpoint from Hugging Face

A successful backup lands at `kai-checkpoints/<stage>/<backup ID>/<stage>-checkpoint.pt` in your private model repo. Use `remote.repo`, `remote.path` and `remote.revision` from `runs/cpt/backup.json` (finished run), `runs/cpt/pause.json` (timed pause), or the terminal receipt. Run `hf auth login` if you are not already authenticated.

Hub file URL: `https://huggingface.co/OWNER/PRIVATE_MODEL_REPO/blob/HUB_COMMIT_SHA/kai-checkpoints/cpt/BACKUP_ID/cpt-checkpoint.pt`

```bash
REPO=OWNER/PRIVATE_MODEL_REPO
CKPT=kai-checkpoints/cpt/BACKUP_ID/cpt-checkpoint.pt
REV=HUB_COMMIT_SHA

hf download "$REPO" "$CKPT" --revision "$REV" --local-dir runs/restored
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-resumed \
  --resume "runs/restored/$CKPT"
```

Kai reads the base model and revision from the checkpoint; a conflicting override is rejected. Resume with the same Kai revision, data split and training settings, using a new output directory. If the new session has a time limit, add `--time-limit` again and set the destination with `KAI_HF_REPO` or `--hf-repo`. See [backup and retry details](docs/time-limits.md).

<a id="loop"></a>
## Loop Transformer (experimental)

Kai can run the same middle block twice in Qwen3.5-2B’s text backbone. By default, it repeats zero-based layers **8–11** (three Gated DeltaNet layers, then one full-attention layer). The second pass takes the first pass’s hidden states; both passes use the same weights. The model keeps its 24 decoder layers but executes 28 layer passes per token. This adds computational depth, not new trainable layers.

![Loop Transformer: layers 0–7 once, shared layers 8–11 twice, then layers 12–23 once. Training shares weights; the current deployment exporter materializes the repeated layers.](docs/assets/kai-loop.svg)

Select `--architecture loop` on the **first** training stage. The example starts with CPT and then runs SFT on an already prepared dialogue split:

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt \
  --output runs/cpt-loop --architecture loop
./kai train sft --data data/sft --init-full runs/cpt-loop \
  --output runs/sft-loop
```

`--init-full` inherits the architecture. If you skip CPT, start a fresh SFT run with `--model Qwen/Qwen3.5-2B --architecture loop` instead. A dense CPT run cannot switch to Loop via `--init-full`.

The defaults are `--architecture-layers 8,9,10,11 --loop-repeats 2 --loop-init damped`. Damping scales the repeated block’s attention and feed-forward output projections at initialization only. The current quantized deployment path uses GGUF. Its exporter makes extra copies of those four layers so each execution has its own KV cache or DeltaNet state. This does not compress the model, and the pipeline has only been tested on small models. Deployment is a separate step after training. See the [architecture guide](docs/architecture-lab.md).

<a id="guides"></a>
## Detailed guides

| Topic | Details |
| --- | --- |
| Environment | [GPU Linux, uv and CUDA wheels](docs/environment.md) |
| Data | [Text cleanup, conversation format and train/validation splits](docs/data-formats.md) |
| Training stages | [CPT](docs/training-stages.zh-TW.md#cpt) · [SFT](docs/training-stages.zh-TW.md#sft) · [RL](docs/training-stages.zh-TW.md#rl) · [QAT](docs/training-stages.zh-TW.md#qat) (Traditional Chinese) |
| GPU selection | [Single card, model splitting and DDP](docs/multi-gpu.md) |
| CUDA acceleration | [SDPA and optional FLA kernels](docs/attention.md) |
| Optimizer and learning rate | [Defaults by stage, Adafactor, AdamW and Muon](docs/optimizers.md) |
| Loop Transformer | [Shared layers and stage transfer](docs/architecture-lab.md) |
| Optional auxiliary training | [MTP flags, weight and checkpoint compatibility](docs/mtp.md) |
| Checkpoints | [Private Hub backup, time limits, retry and restore](docs/time-limits.md) |
| Evaluation and deployment | [Evaluation protocol](docs/stages/04-evaluation.md) · [Quantized deployment and CPU validation](docs/training-stages.zh-TW.md#cpu) (Traditional Chinese) |

For a command's exact options, run `./kai --help` or `./kai train sft --help`. See the [roadmap](ROADMAP.md) for planned work and the [changelog](CHANGELOG.md) for past changes.

**Licensing:** Use data you have permission to train on. Upstream models and tools retain their own licenses; this repository currently has no project-wide license grant.

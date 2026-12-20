# Lai

**Lai is a toolkit for adapting language models to Traditional Chinese as it is used in Taiwan.**

**English** · [繁體中文](README.zh-TW.md)

[Quick start](#quick-start) · [Loop Transformer](#loop) · [Detailed guides](#detailed-guides)

Lai’s primary model architecture is [LoopRes](#loop), a Loop Transformer built on the **text backbone of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)**. Use your own books to adapt the model to a writing style, or reviewed conversations to teach it how to answer. Compare the result against the unchanged base model. Quantized deployment comes after the training work. This repository contains the tooling, not a pretrained Lai checkpoint or corpus.

![Lai workflow: prepare TXT or JSONL, train Qwen3.5-2B, then prepare it for quantized CPU deployment](docs/assets/lai-workflow.svg)

## Quick start

### 1. Set up the environment

Use a Linux Bash terminal on the GPU machine. If uv is not installed, use the [official installer](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

Clone Lai, or enter your existing checkout:

```bash
git clone https://github.com/kyle0518/kai.git lai
cd lai
```

Choose one installation route. If you have a wheel, go straight to A. To build it on a separate machine, [prepare the wheel first](#build-causal-wheel), then use A. To do everything on this machine, use B.

#### A. Install with a prebuilt wheel

**Already have the wheel?** Put the `.whl` and its corresponding `.whl.json` in `wheelhouse/` under the Lai checkout. `--causal-wheel` takes one `.whl` **file**, not a directory or the JSON file. If there is only one causal-conv1d wheel in the folder, run:

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

If the folder contains multiple versions, pass the exact filename instead. Setup uses that wheel without rebuilding causal-conv1d; other dependencies still download normally.

<a id="build-causal-wheel"></a>
**Don't have a wheel and want to build it first?**

On a Linux build machine, enter the Lai checkout and activate a Python and CUDA PyTorch environment matching the training machine. You also need a compatible `nvcc` and C++ compiler. You don't need to run full Lai setup on the build machine before exporting.

```bash
python -m training.build_causal_conv1d_wheel --output wheelhouse
```

Use `--jobs N` to limit the number of parallel compiler processes, for example `--jobs 4`. If the build runs low on RAM, use `--jobs 1`. If you omit the flag, the script uses `MAX_JOBS` when set and 2 otherwise.

Save the `.whl` and `.whl.json` together on storage that survives the session. The JSON records the Python, PyTorch, CUDA, C++ ABI, and wheel checksum. Copy both files to the training checkout's `wheelhouse/` folder, then run the `--causal-wheel` install command above.

#### B. Install without a prebuilt wheel

```bash
bash training/setup-uv.sh
```

Setup creates a Python 3.12 `.venv`, selects a PyTorch wheel for your NVIDIA driver, and installs the [required CUDA packages](docs/attention.md). If there is no matching official wheel, it builds causal-conv1d using local `nvcc`, which can take a while.

#### Check the environment after either route

Run this in the same terminal:

```bash
source .venv/bin/activate && ./lai doctor
```

Wait for `GPU environment checks passed` before training. To require working Gated DeltaNet kernels, run `./lai doctor --require-gdn-kernels` instead.

**Kaggle Notebook:** Put `cd lai`, your chosen install command, and the check above in one `%%bash` cell. Separate `!` lines don't share `cd`, `source`, or `export PATH`. If you installed uv in a different cell, repeat the `export PATH` command above in the setup cell.

In a new terminal, return to the Lai checkout and activate `.venv` again; there's no need to reinstall. If you're using an existing CUDA PyTorch environment, see [installation with `./lai setup`](docs/attention.md#prebuild-and-export-the-causal-conv1d-wheel).

**Optional: back up to Hugging Face.** Create a private model repo, authenticate with write access, then set the destination once per shell:

```bash
hf auth login
export HF_CHECKPOINT_REPO=OWNER/PRIVATE_MODEL_REPO
```

Completed CPT, SFT, RL and QAT runs back up their checkpoints to separate Hub folders by stage. Add `--no-hf-upload` to skip one run.

**Optional: monitor training in Weights & Biases.** Use an existing private W&B project:

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=lai-training  # PROJECT
# export WANDB_ENTITY=YOUR_TEAM
```

Replace `lai-training` with your private project name.

### 2. Prepare your data

Put at least two independent UTF-8 books or articles in a folder of your choice, one `.txt` file each. Replace `--input` below with that folder’s actual path. Lai does not choose an input folder automatically. It searches subfolders but skips environment and cache directories such as `.venv` and `.git`. If TXT filenames clash, Lai lists their full paths.

```bash
./lai clean --input "/path/to/your/txt-folder" --output data/corpus.jsonl --preview
```

Split the cleaned corpus. Keep any source and permission records separately.

```bash
./lai prepare cpt --input data/corpus.jsonl --output data/cpt --preview
```

- `clean --preview` shows what filtering changed in the first two saved documents: how many lines were kept or removed, why lines were dropped, and how the cleaned paragraphs read. With `--check`, it shows the saved paragraphs without rereading the original TXT.
- `prepare --preview` shows split counts and percentages, then the first two samples per split, labeled with the input row and family. Check that training and held-out validation contain the examples you expect.

Use `--preview 1` to show one example, or `--no-progress` to hide the progress bar.

Existing outputs are protected by default. Add `--overwrite` to rebuild them at the same path, or use a different output path to keep both versions.

### 3. Check your GPU and start LoopRes training

Run the planner against your prepared data path. It checks the CUDA GPUs that are actually visible and their free memory, then prints one recommended layout and a ready-to-copy training command. It starts from the pinned Qwen3.5-2B instruction model with LoopRes and chooses the optimizer and precision. Planning does not open your data, download model weights, or start your training run. When both layer splitting and FSDP2 fit, it can briefly compare them on synthetic data.

```bash
./lai plan cpt --data data/cpt
```

Copy the command under **Recommended usage**. To check the training environment, use `./lai doctor`. See [how the planner picks a layout](docs/multi-gpu.md#plan-before-training).

#### Planner options: `./lai plan`

Omit options you want `plan` to choose: optimizer, mixed precision, TF32, and context length. **Any setting you give is held fixed**, except explicit `auto` asks it to choose. Paths are just defaults: if you give a data or output path, the tool keeps it. The command includes the chosen GPU layout flags.

Run `./lai plan --help` to see the options in your terminal.

| Option | Default | What it controls |
| --- | --- | --- |
| `cpt` or `sft` | `cpt` | Choose a fresh full-weight training stage. You can omit `cpt`. |
| `--data DIR` | `data/cpt` or `data/sft` | Puts the prepared data path in the generated command without opening it. |
| `--output DIR` | `runs/cpt-01` or `runs/sft-01` | If omitted, suggests the first free numbered directory. If supplied, uses that exact path and warns if it already exists. |
| `--model MODEL` | Pinned `Qwen/Qwen3.5-2B` (Instruct) | Specify `Qwen/Qwen3.5-2B-Base` for the base model, another compatible Qwen3.5 Hub model, or a local snapshot. |
| `--revision REF` | Built-in Qwen models use their pinned commit | Override the pin with a Hub commit, tag, or branch. Omit for the built-in models and local snapshots. |
| `--architecture {loopres,dense}` | `loopres` | Select the architecture to estimate. |
| `--optimizer {auto,adafactor,adamw,muon}` | `auto` | Prefers Muon for CPT on native BF16 or AdamW for SFT when the same layout fits; can choose Adafactor to save memory. A named optimizer is fixed. |
| `--mixed-precision {auto,bf16,fp16,off}` | `auto` | Use native BF16 when available. Otherwise prefer FP32; CPT can fall back to FP16 with a warning if needed to fit. For SFT, FP16 is opt-in. |
| `--tf32 {auto,on,off}` | `auto` | Independently allow TF32 for eligible FP32 CUDA operations when the selected GPUs support it. |
| `--goal {fit,throughput}` | `fit` | **`fit`:** Start here if you’re not sure the run fits or want to use fewer GPUs. **`throughput`:** Use this for a long run when multiple GPUs are available and you want to finish sooner. It prefers DDP when at least two compatible GPUs can each fit a full training replica. |
| `--parallelism MODE` | Unset (automatic) | Only consider `ddp`, `fsdp2`, `mp`, or `mp-pipeline` when explicitly chosen. |
| `--max-length N` | Start at `2048` tokens | Try shorter windows only if no length was specified. |
| `--batch-size N` | `1` per GPU | Set examples per batch per device. |
| `--json` | Off | Print machine-readable output instead of text. |
| `-h` / `--help` | Off | Show help without probing GPUs. |

#### Start the full run: `./lai train`

Start with this example. Carry over the GPU selection and parallel flags from the planner (for example, add `--parallelism mp` if it recommends layer splitting). Use the context length, batch size and optimizer you gave the planner.

```bash
./lai train cpt --model Qwen/Qwen3.5-2B \
  --architecture loopres --data data/cpt --output runs/cpt-01 --epochs 1
```

| Option | Default | How to change it |
| --- | --- | --- |
| `--model MODEL` | None; required for a fresh run | Pick a compatible Qwen3.5 Hub model or a local snapshot directory. Omit when continuing from a Lai checkpoint or a parent run. |
| `--revision REF` | Built-in Qwen models use their pinned commit | Omit for `Qwen/Qwen3.5-2B-Base`, `Qwen/Qwen3.5-2B`, and local snapshots. Use it to override a pin or select a revision of another Hub model. Continuing runs inherit their pin. |
| `--resume CHECKPOINT_OR_REPO` | Unset | `--resume runs/cpt-01/checkpoint.pt` or `--resume OWNER/PRIVATE_MODEL_REPO` resumes the **same stage and optimizer state** with the recorded model version. Use the original settings. An existing `--output` directory gets a new `resume-NNNN/` child. |
| `--init-full RUN_DIR` | Unset | `./lai train sft … --init-full runs/cpt-01` starts a **new stage** with the prior weights and recorded base revision, but a fresh optimizer. |
| `--epochs` | `1` full pass | `--epochs 2` runs two passes. |
| `--max-steps` | Unset (no step cap) | `--max-steps 2000` stops at 2,000 total optimizer updates or the epoch limit, whichever comes first. |
| `--max-length` | `2048` tokens | `--max-length 1024` uses shorter windows. For [SFT/QAT](docs/training-stages.md#sft), the limit includes the dialogue history and final answer. |
| `--attention-backend` | `auto` (SDPA on CUDA) | `--attention-backend eager` uses the reference full-attention path. See [CUDA training kernels](docs/attention.md) for optional DeltaNet acceleration. |
| `--batch-size` | `1` per GPU | `--batch-size 2` processes two windows at a time per GPU. |
| `--gradient-accumulation` | `16` batches | `--gradient-accumulation 32` doubles the number of batches per update without raising `--batch-size`. |
| `--optimizer` | `adafactor` for full training | `--optimizer muon` or `--optimizer adamw`. See [optimizer settings](docs/optimizers.md). |
| `--mixed-precision`, `--tf32` | Existing behavior when omitted | Copy the planner's explicit settings. For FP32 without TF32, pass `--mixed-precision off --tf32 off`. |
| `--learning-rate` | CPT: `3e-4` Adafactor relative cap, `2e-5` Muon/AdamW | `--optimizer adamw --learning-rate 1e-5` overrides the AdamW rate. See [defaults by stage](docs/optimizers.md#learning-rate). |
| `--save-every` | `50` optimizer updates | `--save-every 100` writes the rolling checkpoint every 100 updates. The run still saves at the end. |
| `--mtp` / `--no-mtp` | Off | Reuse the pretrained Qwen3.5 MTP block for sequential future-token losses. [MTP settings](docs/mtp.md). |
| `--mtp-depth` | `2` extra steps | With MTP enabled, choose `1–3` extra steps. Default scores `t+2` and `t+3` in addition to the main next token. |
| `--mtp-weight` | `0.3` when MTP is on | `--mtp --mtp-weight 0.1` reduces the auxiliary loss weight. |
| `--parallelism {ddp,fsdp2,mp,mp-pipeline}` | Unset (one device) | Choose replicated DDP, sharded FSDP2, serial MP, or pipelined MP. See [multi-GPU options](docs/multi-gpu.md). |
| `--nproc N` | 2 with DDP/FSDP2 | Set local worker count for DDP or FSDP2. MP uses one process on two GPUs. |
| `--hf-repo` | `HF_CHECKPOINT_REPO` if set; otherwise no uploads | `--hf-repo OWNER/PRIVATE_MODEL_REPO` enables the final backup and overrides the shell setting. |
| `--wandb-project PROJECT` | `WANDB_PROJECT` if set; otherwise no tracking for a fresh run | `--wandb-project lai-training` enables monitoring. `--resume` reuses the recorded W&B run. |
| `--time-limit` | Unset (no timer) | `--time-limit 4h` starts the clock at launch and backs up before time runs out. Requires a private repo via `HF_CHECKPOINT_REPO` or `--hf-repo`. See [timed runs](docs/time-limits.md). |
| `--upload-buffer` | With a timer, the smaller of 15 minutes and 20% of the time limit | `--upload-buffer 20m` reserves 20 minutes for saving and uploading. |

With full CPT windows, the default batch and accumulation give about 32K supervised tokens per update on one GPU. With DDP, multiply by the number of GPUs. Actual counts appear in `metrics.jsonl`.

Training reports the data split, runtime, progress and validation in readable text. `clean`, `prepare`, and `train` share one progress-bar style. Interactive terminals and newly built Kaggle notebooks update the display in place. DDP terminals, manual notebook shell commands, and redirected logs use readable progress lines. Training labels startup and validation before tracking completed updates. To consume the original console JSON, pass `--log-format json` or set `LAI_LOG_FORMAT=json`. The complete per-step metrics are still in `runs/cpt-01/metrics.jsonl`; validation before and after training is in `runs/cpt-01/summary.json`.

#### Resume from your Hugging Face repo

On the first run, pass `--model` for the original Qwen weights and `--hf-repo OWNER/PRIVATE_MODEL_REPO` for backups. On another machine, check out the same Lai Git revision, supply the same data and run `hf auth login`:

```bash
./lai train cpt --resume OWNER/PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-02 --epochs 2 --max-steps 200
```

Lai downloads the latest checkpoint for this stage, restores the saved architecture, optimizer and step, and updates `lai-checkpoints/cpt/latest/cpt-checkpoint.pt` in the same private repo on completion or a timed pause. Old versions remain accessible by the commit from the backup receipt. Only checkpoints are uploaded; manage data and code separately. An optimizer-step limit is cumulative. Reuse the same `--init-full` or `--init-adapter` if the run had a parent. If the checkpoint stopped at step 100, this example continues to step 200, not for 200 additional steps. [Restore older checkpoints](docs/time-limits.md#retry-or-resume)

**Reuse your output directory.** With `--resume`, an existing `--output runs/cpt-01` writes the next session under `runs/cpt-01/resume-0001`, then `resume-0002`, and prints the actual path. A fresh path is used as given. Existing artifacts are not overwritten. Pass the completed child directory to `--init-full` if you start a new stage. For multi-GPU runs, use Lai’s `--nproc` launcher to reuse an output directory; with direct `torchrun`, pass a fresh path shared by all ranks.

**Continue the same W&B chart.** If the previous run used W&B, the same `--resume` command reuses its project and run ID without rewriting points already logged. On another machine, install W&B and sign in to an authorized account. To resume locally, replace `OWNER/PRIVATE_MODEL_REPO` with `runs/cpt-01/checkpoint.pt`.

#### Start SFT after finishing CPT

If CPT is complete and you want to start SFT rather than resume CPT, prepare `data/sft` and pass the completed CPT output directory to `--init-full`:

```bash
./lai train sft --data data/sft --init-full runs/cpt-02 \
  --output runs/sft-01 --epochs 1
```

SFT inherits the CPT weights and architecture but starts with a new optimizer and, if enabled, a new W&B run. If CPT finished in the first session, point `--init-full` to `runs/cpt-01`. When switching machines, keep the completed directory’s `checkpoint.pt`, `run.json` and `summary.json`; automatic Hub backup only uploads the checkpoint.

<a id="loop"></a>
## Loop Transformer: LoopRes

LoopRes is Lai’s main architecture. It supports full-weight CPT, SFT and unquantized evaluation on CPU/CUDA, with optional two-GPU layer splitting for CUDA training. CPT/SFT can enable [recurrent MTP](docs/mtp.md). It does not support RL, quantized export or TPU. For the layer schedule and residual connections, see the [LoopRes architecture guide](docs/architecture-lab.md#loopres-design).

Compare real Dense and LoopRes generation with `./lai bench-generate --device cuda` (TTFT and decode included, cache on for both by default). See the [Kaggle benchmark recipe](docs/forward-speed.zh-TW.md).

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
| Model architecture | [LoopRes layer schedule and residual connections](docs/architecture-lab.md#loopres-design) · [Dense baseline](docs/architecture-lab.md#dense) |
| Optional auxiliary training | [MTP flags, weight and checkpoint compatibility](docs/mtp.md) |
| Checkpoints | [Private Hub backup, time limits, retry and restore](docs/time-limits.md) |
| Training monitoring | [Weights & Biases setup and resuming a run](docs/wandb.md) |
| Evaluation and deployment | [Evaluation protocol](docs/stages/04-evaluation.md) · [Quantized deployment and CPU validation](docs/training-stages.md#cpu) |

For a command's exact options, run `./lai --help` or `./lai train sft --help`. See the [roadmap](ROADMAP.en.md) for planned work.

**Licensing:** Use data you have permission to train on. Upstream models and tools retain their own licenses; this repository currently has no project-wide license grant.

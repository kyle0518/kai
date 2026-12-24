# KAI

**Adapt a language model to Taiwanese Traditional Chinese with your own data.**

**English** · [繁體中文](README.zh-TW.md) · [Quick start](#quick-start) · [CPT](#cpt) · [SFT](#sft) · [RL](#rl) · [Common options](#common-options) · [Guides](#guides) · [Model switches](#model-switches)

KAI is an open-source training toolkit built on the text backbone of the [Qwen3.5-2B instruction model](https://huggingface.co/Qwen/Qwen3.5-2B). Use articles for continued pretraining (CPT), reviewed conversations for supervised fine-tuning (SFT), then compare against the original model. Dense is the default backbone for both planning and training. Use `--loop` to opt into [Loop](#loop). Both architectures train all text weights. This repository ships tools, not KAI weights or a corpus.

![KAI workflow: prepare data, train and evaluate](docs/assets/kai-workflow.svg)

## Quick start

### 1. Set up the environment

Use Bash on a Linux machine with an NVIDIA GPU. If you don't have uv, use the [official installer](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

```bash
git clone https://github.com/kyle0518/kai.git
cd kai
```

**Choose one install route.** If you have a causal-conv1d wheel, go to A. You can also [prebuild it](#build-causal-wheel) and then use A. For a direct install without a wheel, use B.

#### A. Install with a prebuilt wheel

If you already have the wheel, skip the build. Pass its file path, not a directory. KAI-exported wheels can be renamed and installed directly from read-only storage: setup checks compatibility inside the archive and uses a temporary filename for the installer. Keep the matching JSON alongside the wheel if you have it so setup can verify the checksum. Official wheels that carry compatibility details only in their release filenames must keep those names.

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

<a id="build-causal-wheel"></a>
**Don't have a wheel and want to build it first?** On the build machine, enter the KAI checkout and activate a Python and CUDA PyTorch environment matching the training machine. You also need a compatible `nvcc` and C++ compiler. You don't need to run full KAI setup before building.

```bash
python -m training.build_causal_conv1d_wheel --output wheelhouse
```

Use `--jobs N` to limit parallel compiler processes (for example, `--jobs 4`). If RAM is tight, use `--jobs 1`. If omitted, the script uses `MAX_JOBS` when set and 2 otherwise. Save the `.whl` and `.whl.json` on persistent storage, then copy both to the training checkout's `wheelhouse/` and run the install command above. Other dependencies still install normally; you don't need a fully offline wheelhouse.

#### B. Install without a prebuilt wheel

```bash
bash training/setup-uv.sh
```

Setup creates a Python 3.12 `.venv`, selects the CUDA PyTorch build, and installs the [required CUDA packages](docs/attention.md). If there is no matching official wheel, it compiles causal-conv1d with local `nvcc`, which can take a while.

#### Check the environment

```bash
source .venv/bin/activate && ./kai doctor
```

Continue after `GPU environment checks passed`. To require working Gated DeltaNet acceleration, use `./kai doctor --require-gdn-kernels`. In a new terminal, activate `.venv` again; no reinstall is needed.

#### Optional: checkpoint backups and training metrics

**Hugging Face backups.** Create a private model repo. In the same terminal you use for training, sign in with a token that has write access and set the repo as the backup destination:

```bash
hf auth login
export HF_CHECKPOINT_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

**Weights & Biases metrics.** With `.venv` active, install the optional dependency, sign in, and set the project that should receive your training metrics:

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=YOUR_PROJECT
# For a team project, optionally set: export WANDB_ENTITY=YOUR_TEAM
```

### 2. Prepare data

Start with UTF-8 articles or books from at least two independent sources, with one uniquely named `.txt` file per document. Replace the input path with your TXT folder:

```bash
./kai clean --input "/path/to/your/txt-folder" --output data/corpus.jsonl --preview
./kai prepare cpt --input data/corpus.jsonl --output data/cpt --preview
```

`clean --preview` shows what was removed; `prepare --preview` shows examples from both splits. Add `--overwrite` only to rebuild existing outputs, or `--check` to verify them. If you already have JSONL, skip cleaning and see the [data formats guide](docs/data-formats.md).

<a id="sft-studio"></a>
### 2A. Optional: generate reviewed SFT dialogues

`sft-data` generates multi-turn conversations with OpenAI, Mistral, or Gemini, using KAI's character and an optional SillyTavern V2/V3 card. Keep credentials and the workspace outside the Git checkout. The defaults are `~/.config/kai/sft-studio.env` (mode `600`) and `~/.local/share/kai/sft-studio`; environment variables override the secrets file.

```bash
./kai sft-data init
# Edit the external secrets file and select models available to your accounts.
./kai sft-data doctor
./kai sft-data estimate --budget-tokens 50000
./kai sft-data generate --budget-tokens 50000 --limit 2 --concurrency 2
./kai sft-data review
./kai sft-data export --output "$HOME/.local/share/kai/sft-studio/approved.jsonl"
./kai prepare sft --input "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --reviewed --output data/sft-generated
```

Use `./kai sft-data import-card /path/to/card.png` for a SillyTavern JSON or PNG card. `first_mes` stays character data, prompt-override fields are ignored, and every generated conversation requires human review. The budget is a conservative input+output **token** limit, not a dollar guarantee. See the [SFT Studio guide](docs/sft-studio.zh-TW.md) for configuration, budgeting, card import, resume, and export details.

<a id="common-options"></a>
### 3. Plan and start training

#### Plan the run

Run the command printed under **Recommended usage**. The planner checks free VRAM on the visible GPUs and defaults to the pinned Qwen3.5-2B instruction model with the stock Dense backbone. Add `--loop` to plan Loop. It does not start a persistent training run. It uses short synthetic trials for throughput and, when prepared data is available, counts the real training tokens to estimate time for each timed layout.

```bash
./kai plan cpt --data data/cpt
```

| Option | When to use it |
| --- | --- |
| `--goal fit` / `--goal throughput` | Use `fit` (default) to see what runs with fewer GPUs. Use `throughput` when several GPUs are free and you want a shorter run; it prefers DDP if at least two compatible GPUs can each hold a full training replica. |
| `--data DIR` | Set the prepared data path in the recommended command, such as `data/cpt`. |
| `--output DIR` | Name the run directory. Leave it out of `plan` to get the first unused numbered path, such as `runs/cpt-01`. |
| `--model MODEL` | Start from a different compatible Qwen3.5 model or a local snapshot. |
| `--loop` | Estimate Loop; omit for the stock Dense backbone. |
| `--gated-residual` | Include the layer-level Attention/GDN and MLP residual gates in estimates and trials (Dense or Loop). |
| `--max-length N` | Set the token limit for each CPT window or SFT conversation. Shorten it if VRAM is tight. |
| `--batch-size N` | Set how many examples each GPU processes at once. |
| `--optimizer NAME` | Fix the optimizer, for example `adafactor` if memory is tight; `mix` reads a [group config](docs/optimizers.md#mixed-optimizer). |
| `--mixed-precision MODE` | Set compute precision explicitly, for example `bf16` on a compatible GPU. |
| `--parallelism MODE` | Evaluate only the specified multi-GPU layout, such as `ddp` or `fsdp2`. |

See the [GPU planner guide](docs/multi-gpu.md#plan-before-training) for how KAI chooses a layout.

#### Set training options manually

To run training without the planner, specify the settings directly. An existing output directory can be reused:

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --loop \
  --data data/cpt --output runs/cpt-01 --optimizer adafactor \
  --max-length 1024 --mixed-precision auto
```

| Option | When to use it |
| --- | --- |
| `--data DIR` | Use the directory created by `prepare`, such as `data/cpt`. |
| `--output DIR` | If this path exists as a directory, a fresh run writes to a new `run-NNNN/` child and `--resume` writes to a new `resume-NNNN/` child. Previous files are untouched. |
| `--model MODEL` | Start from a different compatible Qwen3.5 model or a local snapshot. |
| `--loop` | Use Loop; omit for the stock Dense backbone. |
| `--gated-residual` | Enable the [layer-level residual gates](#gated-residual); off by default. |
| `--max-length N` | Set the token limit for each CPT window or SFT conversation. Shorten it if VRAM is tight. |
| `--batch-size N` | Set how many examples each GPU processes at once. |
| `--optimizer NAME` | Fix the optimizer, for example `adafactor` if memory is tight; `mix` reads a [group config](docs/optimizers.md#mixed-optimizer). |
| `--mixed-precision MODE` | Set compute precision explicitly, for example `bf16` on a compatible GPU. |
| `--parallelism MODE` | Choose a specific multi-GPU layout, such as `ddp` or `fsdp2`. |
| `--gradient-accumulation N` | Combine more batches per optimizer update without increasing the per-GPU batch size. |
| `--epochs N` / `--max-steps N` | Set full passes through the data and, optionally, a cap on total optimizer updates. |
| `--resume CHECKPOINT_OR_REPO` | Continue the same stage from a local checkpoint or private Hugging Face repo, keeping optimizer state. [Resume guide](docs/time-limits.md) |
| `--init-full RUN_DIR` | Start [SFT from a completed CPT run](docs/training-stages.md#sft), keeping the text weights and starting a fresh optimizer; choose the model switches again. |

See the [command reference](docs/cli-reference.md) for defaults and other options.

## Complete workflows

Complete the environment setup above and run these commands from the repository root. The examples use `D="$PWD/work"`; replace it with persistent storage that has enough space. Use only data you are authorized to train on, and retain source, version, and review records. See the common options above and the [command reference](docs/cli-reference.md). `plan` supports fresh CPT and SFT only; RL starts from a completed SFT run. For each stage, follow **data preparation → preflight → training → evaluation on the same questions**. CPT and RL are optional experiments, not steps that must be run merely to complete the pipeline.

<a id="cpt"></a>
## CPT: continued pretraining on Traditional Chinese text

**Purpose:** help the model become familiar with Taiwanese Traditional Chinese prose. This is not dialogue fine-tuning, and SFT does not always require CPT first.

**1. Prepare and check the data.** Use one UTF-8 TXT file per book or article, with unique filenames and at least two independent source families. Existing JSONL can instead provide a unique `doc_id` and `text` on each line. Chapters from the same book must share a `family_id` so they cannot leak across the train/validation split.

```bash
D="$PWD/work"
mkdir -p "$D/data" "$D/runs"
./kai clean --input "/path/to/your/txt-folder" \
  --output "$D/data/books.jsonl" --manifest "$D/data/books-clean.json" --preview
./kai prepare cpt --input "$D/data/books.jsonl" \
  --output "$D/data/cpt" --preview
./kai prepare cpt --check --output "$D/data/cpt"
./kai train cpt --dry-run --data "$D/data/cpt" \
  --model Qwen/Qwen3.5-2B --no-hf-upload
```

`clean --preview` and `prepare --preview` inspect cleaning and split samples; `--check` only reads existing outputs. CPT defaults to 2,048-token windows, and context does not carry across windows.

**2. Plan and train.** Prefer the command printed by `plan`; the following is a manual example and requires a new output directory:

```bash
./kai plan cpt --data "$D/data/cpt"
./kai train cpt --model Qwen/Qwen3.5-2B \
  --data "$D/data/cpt" --output "$D/runs/cpt" --epochs 1
```

**3. Validate and hand off.** Check for finite loss and a reloadable checkpoint, and retain `run.json`, `summary.json`, `metrics.jsonl`, and `checkpoint.pt`. To move to SFT, pass the **actual completed CPT run directory** with `--init-full`, not `--resume`, which is for the same stage. Keep a direct-SFT baseline so you can tell whether CPT actually helps. See the [CPT stage guide](docs/training-stages.md#cpt) and [data formats](docs/data-formats.md).

<a id="sft"></a>
## SFT: supervised fine-tuning on demonstrations

**Purpose:** teach the model how to answer, ask follow-up questions, and correct itself using high-quality demonstrations rather than memorizing prose.

**1. Prepare reviewed conversations.** Use one JSONL conversation per line with `family_id` and `messages`. An optional opening `system` message is allowed; subsequent `user` and `assistant` messages must alternate and the conversation must end with `assistant`. Only the final assistant answer contributes to loss. Overlength examples are rejected rather than silently truncated.

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

**2. Split, check, and preflight.** `--reviewed` means that you performed human review; it is not an automatic review. Related rewrites should share a `family_id`, and train/validation families must remain disjoint.

```bash
D="$PWD/work"
./kai prepare sft --input "$D/private/dialogues.jsonl" \
  --reviewed --output "$D/data/sft" --preview
./kai prepare sft --check --output "$D/data/sft"
./kai train sft --dry-run --data "$D/data/sft" \
  --model Qwen/Qwen3.5-2B --no-hf-upload
```

For generated data, first follow the [SFT Studio workflow](#sft-studio): `init → doctor → estimate → generate → review → export`. Pass only the approved `approved.jsonl` export to `prepare sft --input`; generation does not replace human review. See the [SFT Studio guide (Traditional Chinese)](docs/sft-studio.zh-TW.md) for credentials, cards, budgets, and export details.

**3. Plan and train.** Use `--init-full` to start from CPT. For a direct-SFT baseline, omit it, add `--model Qwen/Qwen3.5-2B`, and choose a different new output directory.

```bash
./kai plan sft --data "$D/data/sft"
./kai train sft --data "$D/data/sft" \
  --init-full "$D/runs/cpt" --output "$D/runs/sft" \
  --max-length 2048 --epochs 1
```

**4. Resume and evaluate.** Same-stage resumption requires the same data, base model, architecture, and hyperparameters; pass the previous `checkpoint.pt`. Step limits are absolute, so increase `--epochs` after completing an epoch. Use `--init-full`, not `--resume`, when changing stages.

```bash
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" \
  --output "$D/runs/sft-resumed" \
  --resume "$D/runs/sft/checkpoint.pt" --max-length 2048 --epochs 2
./kai eval --device cuda --full-run "$D/runs/sft" \
  --output "$D/runs/eval-sft"
```

Compare the stock model, direct SFT, and CPT+SFT with identical prompts and decoding settings, followed by human blind review; training loss alone is not acceptance. See the [SFT stage guide](docs/training-stages.md#sft) and [dialogue data and evaluation](docs/paired-evaluation.md).

<a id="rl"></a>
## RL: RLOO/RLVR with verifiable answers

**Purpose:** reward only answers with an objective, independently reproducible ground truth. Open-ended role-play and value judgments are not suitable for this reward directly.

**1. Prepare verifiable tasks.** Each line contains `prompt`, an exact `answer`, and `family_id`. Related variants share a family, and evaluation questions must not enter training. Answers are scored by exact comparison after trimming surrounding whitespace, so test the verifier with positive, negative, and formatting edge cases first.

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

**2. Split, check, and preflight.** RL has no `plan` subcommand. `--init-full` must point to a completed full-parameter Dense SFT run; dry-run also checks that parent run and the tokenizer.

```bash
D="$PWD/work"
./kai prepare rl --input "$D/private/rl.jsonl" \
  --output "$D/data/rl" --preview
./kai prepare rl --check --output "$D/data/rl"
./kai train rl --dry-run --data "$D/data/rl" \
  --init-full "$D/runs/sft" --no-hf-upload
```

**3. Start with a small run, then evaluate.** This example caps updates at 20 and samples four answers per prompt; adjust for a real experiment. Groups whose samples are all correct or all incorrect produce no update, and `no_signal` is not completed training.

```bash
./kai train rl --data "$D/data/rl" \
  --init-full "$D/runs/sft" --output "$D/runs/rl" \
  --max-steps 20 --group-size 4
./kai eval --device cuda --full-run "$D/runs/rl" \
  --output "$D/runs/eval-rl"
```

Evaluate SFT and RL separately with identical prompts and decoding settings. Compare unseen-family accuracy, formatting, and human blind review, and retain an equal-budget SFT control. Higher reward does not necessarily mean better quality; roll back to SFT if readability, honesty, or general dialogue regresses. See the [RL stage guide](docs/training-stages.md#rl) and [post-training branches](docs/stages/03-post-training.md).

For all three stages, retain complete run and evaluation records. Before delivery, use the [cross-stage evaluation and regression guide](docs/stages/04-evaluation.md) to check unseen questions, privacy, honesty, and general capability. Do not commit private data, weights, or credentials.

<a id="model-switches"></a>
## Four model improvements

KAI adds four optional improvements to the Qwen3.5 text backbone. Add the flags you want to `./kai plan` or `./kai train`; you can combine them.

| Improvement | What it does | Flag |
| --- | --- | --- |
| <a id="ple"></a>[N-gram PLE](docs/architecture-lab.md#n-gram-ple-placement) | Uses shared two- and three-token lookups at the input, thinking-core start, and thinking-core end boundaries. | `--ple` |
| <a id="gated-residual"></a>[Gated Residual](docs/architecture-lab.md) | Gives the DeltaNet/Attention and MLP branches separate gates to control how much each writes back to the backbone. | `--gated-residual` |
| <a id="loop"></a>[Loop Transformer](docs/dual-loop.md) | Runs two central cores one extra time each with shared weights and independent second-pass gates. | `--loop`; optional `--loop-layers N` |
| [MTP](docs/mtp.md) | Trains the model to predict later tokens as well as the next token. It does not enable speculative decoding. | `--mtp` |

Loop defaults to an 8-layer central core and adapts its position to the model config (24, 32, and 64 layers are supported). `--loop-layers N` changes a fresh run's width in complete four-layer groups; execution remains A→A→B→B with two gates and uses D+N visits/cache slots. Fresh Dense PLE follows the resulting three segment boundaries. Resume and evaluation restore the exact saved interval and PLE index rather than applying new defaults.

**Measure training cost.** Compare stock Dense with the selected features on the same base model. Drop any flag to leave that feature off.

```bash
# Training: compare complete optimizer updates with all four features on.
./kai bench-train --model Qwen/Qwen3.5-2B --device cuda \
  --loop --ple --gated-residual --mtp \
  --max-length 128 --gradient-accumulation 2 --warmup 1 --repeats 3
```

Training reports the percentage change in time per update and supervised tokens/s on matched synthetic batches.

For the implementation, start with [the transformer forward pass](kai_model/forward.py) or the [repository map](docs/codebase.md).

<a id="guides"></a>

## Detailed guides

- **Environment:** [Linux GPU setup](docs/environment.md) · [CUDA kernels and wheels](docs/attention.md)
- **Training:** [Data formats](docs/data-formats.md) · [CPT, SFT, RL and QAT](docs/training-stages.md) · [Commands and flags](docs/cli-reference.md)
- **Evaluation:** [Compare with the original model](docs/stages/04-evaluation.md)
- **Performance:** [Multi-GPU and precision](docs/multi-gpu.md) · [Optimizers and learning rates](docs/optimizers.md) · [MTP](docs/mtp.md)
- **Long runs:** [Private backups, time limits and resume](docs/time-limits.md) · [Weights & Biases](docs/wandb.md)
- **Project:** [Roadmap](ROADMAP.en.md)

**Licensing:** Use data you have permission to train on. Third-party models and tools retain their own licenses. This repository does not currently include a project-wide license.

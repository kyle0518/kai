# KAI

**Train and adapt a language model with your own data.**

**English** · [繁體中文](README.zh-TW.md) · [Documentation](docs/README.md) · [Architecture](#kai-architecture) · [Setup and shared options](#setup-and-shared-options) · [CPT](#cpt) · [SFT](#sft) · [Chat](#chat) · [RL](#rl) · [Model switches](#model-switches) · [Guides](#guides)

KAI is an open-source training toolkit for adapting the text backbone of the Qwen3.5 Dense instruction-model family. The architecture is designed for the family rather than a specific model size. CPT, SFT and RL cover language adaptation. For 4-bit deployment, [QAT](docs/guides/training-stages.md#qat) is an optional follow-up stage.

| Stage | Best for | Input data | Prerequisite |
| --- | --- | --- | --- |
| [CPT](#cpt) | Continue pretraining on continuous text | Articles, books, and other continuous text | None |
| [SFT](#sft) | Teach dialogue, instruction following, persona, and response format | Reviewed conversations | None; may follow CPT |
| [RL](#rl) | Improve correctness with verifiable answers | Tasks with exact answers | A completed SFT run |

**Start with SFT, then add CPT or RL only when needed.** CPT and RL are optional experiments, not mandatory steps. Planning and training use the stock Dense backbone by default; add `--loop` to opt into [Loop](#model-switches). Both architectures train all text weights. This repository ships tools, not KAI weights or a corpus.

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) is a lightweight option for rapid architecture and training-pipeline validation. Choose any compatible Qwen3.5 Dense model or local snapshot with `--model`, according to your hardware and quality goals. Loop and PLE placement adapt to the selected model's depth; see the [architecture reference](docs/reference/architecture-lab.md).

![KAI workflow: prepare data, train and evaluate](docs/assets/kai-workflow.svg)

## KAI architecture

The diagrams illustrate the `--kai` preset on Qwen3.5 Dense. Layer numbers start at zero; the illustrated default positions adapt to the selected model's depth. PLE writes back after the indicated layer's first visit.

![Qwen3.5 Dense and KAI backbone](docs/assets/kai-overview.PNG)

![Default layer ranges and PLE positions](docs/assets/kai-layer-positions.PNG)

<details>
<summary>Layer and module details</summary>

![KAI decoder layer](docs/assets/kai-layer.PNG)

![LastKV chunk reuse](docs/assets/kai-lastkv.PNG)

![PLE readout and writeback](docs/assets/kai-ple.PNG)

![Loop pass gate](docs/assets/kai-loop-gate.PNG)

</details>

## Setup and shared options


### 1. Install the environment

Use Bash on a Linux machine with an NVIDIA GPU. If you don't have uv, use the [official installer](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

```bash
git clone https://github.com/kyle0518/kai.git
cd kai
```

#### Common environment selection (A, B and C)

All three routes use the same environment selector, independent of how you obtain the causal-conv1d wheel. Setup detects the active Python, installed PyTorch, NVIDIA driver and actual CUDA toolkit, then selects a matching pinned stack:

| Profile | CPython | PyTorch | Transformers | CUDA wheels |
| --- | --- | --- | --- | --- |
| `primary` | 3.11 / 3.12 | 2.12.0 | 5.27.1 | `cu126`, `cu130` |
| `legacy` | 3.10 | 2.11.0 | 5.20.2 | `cu128` |

Choose the environment policy for any setup command below:

- **Auto (default):** preserve a compatible existing `.venv` first. If none exists, reuse a compatible preinstalled image (including PyTorch + JupyterLab); if no compatible image is available, create an isolated primary Python 3.12 environment. An incompatible existing `.venv` is not silently replaced.
- **Strict image reuse (`--reuse-image`):** require a compatible image-backed `.venv` or create an overlay from a compatible image. KAI preserves the image's PyTorch and native libraries, installing only missing or mismatched training dependencies locally. If reuse is not possible, setup stops instead of downloading a replacement PyTorch. This does not prohibit downloads of other dependencies or source compilation.
- **Isolated installation (`--no-reuse-image`):** do not use the image's packages. Use `--profile primary` or `--profile legacy` to select an explicit stack. Without an existing environment or an explicit profile/backend, the default is primary.
- **Optional overrides:** `--profile primary` / `--profile legacy` and `--cuda-backend cu126` / `cu128` / `cu130` work with every route. An explicit backend selects its associated profile and must agree with an explicit profile. A mismatched profile or unsupported driver is rejected. Primary requires driver support for at least CUDA 12.6; legacy requires at least CUDA 12.8.

For an image with Python 3.10 and PyTorch 2.11.0+cu128, strict image reuse automatically selects `legacy` instead of downloading primary Torch. Run from the image's original Python environment; if the shell uses a different interpreter than Jupyter, check `sys.executable` in the notebook and pass its absolute path with `--image-python` when creating the overlay.

**Switching from an old `.venv`:** stop any jobs using that checkout environment and deactivate it if active. Strict reuse rejects an isolated `.venv`, even if its Torch matches; it also rejects an incompatible or broken image-backed environment. Keep the old environment rather than deleting it:

```bash
mv -T -n -- .venv .venv-old
```

If `.venv-old` already exists, choose another unused backup name; this command will not overwrite it or move `.venv` inside it. Return to the image's original interpreter and rerun your chosen route with `--reuse-image`. Do not rename the new overlay between C's two setup steps.

See the [environment guide](docs/guides/environment.md) for selection details, including the legacy profile's packed-kernel limitations.

**Choose one install route.** Use A when you have a causal-conv1d wheel, B for direct installation, or C to build your own wheel first.

#### A. Install with a prebuilt wheel

Auto environment selection:

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

Strict image reuse:

```bash
bash training/setup-uv.sh --reuse-image --causal-wheel wheelhouse/causal_conv1d-*.whl
```

The glob in these examples (and in C) must match exactly one wheel; otherwise specify its exact filename. Choose a wheel for the target platform, Python ABI, PyTorch build, CUDA build and C++ ABI. A primary-profile wheel cannot be reused on the legacy stack merely because both have CUDA. KAI-exported wheels can be renamed and installed from read-only storage: setup checks compatibility inside the archive and uses a temporary filename for the installer. Keep the matching `.whl.json` beside the wheel for checksum and recorded CUDA architecture evidence. Setup verifies a real convolution on every visible target GPU; matching the ABI alone does not guarantee GPU compatibility.

#### B. Install without a prebuilt wheel

Auto environment selection:

```bash
bash training/setup-uv.sh
```

Strict image reuse:

```bash
bash training/setup-uv.sh --reuse-image
```

Setup installs the required CUDA packages (including pinned Liger Kernel) and detects compatible optional FlashAttention backends. If no compatible causal-conv1d wheel is available, it compiles from source with local `nvcc`, which can take a while. Strict image reuse does not bypass that compiler requirement; if your image lacks a suitable compiler, use a matching prebuilt wheel (A) instead.

#### C. Build your own wheel before installing CUDA kernels

First prepare the chosen pinned CUDA environment **without** installing or compiling GPU kernels.

Auto environment selection:

```bash
bash training/setup-uv.sh --skip-kernels
```

Strict image reuse:

```bash
bash training/setup-uv.sh --reuse-image --skip-kernels
```

A source build needs a real CUDA toolkit with a compatible `nvcc` and C++ compiler. The CUDA version in `nvidia-smi` is driver compatibility, not proof that the local toolkit is installed. Check the actual prepared environment before compiling:

```bash
nvidia-smi
command -v nvcc && nvcc --version
.venv/bin/python -c 'import torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)'
```

Use a toolkit matching the prepared PyTorch CUDA build (`cu126`: CUDA 12.6, `cu128`: CUDA 12.8, `cu130`: CUDA 13.0; a compatible newer minor version of the same major family may also work). Point `CUDA_HOME` to the actual installed toolkit if necessary. For auto setup, a compatible compiler family can influence wheel selection; to retain a particular compatible image build, specify its matching `--cuda-backend` but ensure an appropriate toolkit is installed before compiling. A runtime-only image may pass the PyTorch checks and still be unable to compile; use a compatible prebuilt wheel instead if you do not have a compiler.

**Missing `nvcc` on Ubuntu 22.04 x86_64?** Install the versioned, Toolkit-only package from NVIDIA, not the distribution's unversioned `nvidia-cuda-toolkit` (which may select a different CUDA version). Configure the NVIDIA repository once (skip the first two lines if it is already configured):

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

Choose **one** of the following blocks according to the prepared environment's `torch.version.cuda`, not the CUDA version reported by the driver. On a managed or preinstalled image, check held packages and simulate the selected installation first (example for CUDA 12.8; use the corresponding package for other versions):

```bash
apt-mark showhold
apt-get -s install cuda-toolkit-12-8 build-essential
```

The full Toolkit installation below is only for environments without package conflicts. A platform may hold runtime libraries such as cuBLAS, cuDNN or NCCL at an older patch version. If the simulated installation reports unsatisfied dependencies or proposes changing protected runtime components, stop; do not remove the holds, force upgrades or downgrade the platform libraries. Ask the administrator for compiler/development packages compatible with that image's installed runtime, or use a matching prebuilt wheel (A).

**CUDA 12.8 (legacy PyTorch 2.11.0+cu128)**

```bash
sudo apt-get install cuda-toolkit-12-8 build-essential
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 12.6 (primary PyTorch 2.12.0+cu126)**

```bash
sudo apt-get install cuda-toolkit-12-6 build-essential
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 13.0 (primary PyTorch 2.12.0+cu130)**

```bash
sudo apt-get install cuda-toolkit-13-0 build-essential
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

These versioned Toolkit packages do not include the NVIDIA driver and do not replace the image's PyTorch. Do not install the driver-inclusive `cuda` package for this purpose. Run the build in the same shell as the exports (separate notebook shell commands do not inherit each other's exports). If you lack admin access, use a compatible prebuilt wheel or ask your administrator to install the Toolkit. For other distributions, see NVIDIA's official installation guides for [CUDA 12.6](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-linux/index.html), [CUDA 12.8](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-installation-guide-linux/index.html), and [CUDA 13.0](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-installation-guide-linux/index.html).

Build with the prepared interpreter, not the system or notebook Python:

```bash
.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse
```

Finish setup using the exported wheel. Keep the same `.venv` and environment policy you used for the preparation step.

Auto environment selection:

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

Strict image reuse (after preparing with `--reuse-image --skip-kernels`):

```bash
bash training/setup-uv.sh --reuse-image --causal-wheel wheelhouse/causal_conv1d-*.whl
```

If you specified a profile or CUDA backend when preparing, use the same overrides when finishing. This reuses the existing pinned PyTorch and installs the remaining CUDA packages without rebuilding causal-conv1d. The wheel build automatically chooses the largest useful compiler pool from available CPU cores and RAM, including container limits; use the builder’s `--jobs N` or `MAX_JOBS=N` to override. See [CPU compilation policy](docs/attention.md#cpu-compilation-and-workers). Save the `.whl` and `.whl.json` on persistent storage and copy both to a target with the same compatible Python/PyTorch/CUDA/C++ ABI and GPU architecture coverage if needed.

**For all three routes:** if one required CUDA package fails, setup still attempts the independent packages and reports each as READY, FAILED or SKIPPED. A failing causal-conv1d build does not stop FLA or Liger installation. Successful packages remain installed; setup exits nonzero until every required package passes its applicable checks.

#### Activate the environment

In a Bash terminal, activate the prepared environment once per shell. If notebook commands run in separate shells, use `.venv/bin/python` explicitly instead.

```bash
source .venv/bin/activate
```

#### Optional: check the environment

```bash
./kai doctor
```

In Jupyter/Kaggle, from the KAI checkout, run `%load_ext training.notebook` once per kernel, then use `%kai doctor` or `%kai verify cpt --kai` in a cell. The same CLI arguments apply, with live logs replaced by the final report on success. See the [notebook CLI instructions](docs/reference/cli-reference.md#train).

If you run Doctor, `GPU environment checks passed` confirms the preflight. To require working Gated DeltaNet acceleration:

```bash
./kai doctor --require-gdn-kernels
```

For a portable training acceptance check on another GPU machine, run:

```bash
./kai doctor --gpu-smoke --output gpu-smoke.json
```

This runs the environment preflight plus a tiny locally constructed Qwen3.5 forward/backward/optimizer update and checkpoint save/load/resume parity on every visible GPU. It does not download model weights, read datasets, use API keys, or access the network. Add `--check-ce` to include CE backend parity, or use `--gpu-smoke tiny` to skip the resume check. The command exits nonzero on failure and atomically writes the JSON report, including failed checks.

Run the isolated hardware regression suite on the target GPU host separately from the smoke check:

```bash
./kai doctor --gpu-tests --json gpu-tests.json
```

It uses small local fixtures rather than model-weight downloads or a training dataset. Doctor GPU tests and Verify attempt their compatible default checks without a total time limit. Select only the relevant groups (for example, `--gpu-tests transfer ce parallel`), or set `--budget-seconds N` when you explicitly need a total limit. The independent `--timeout N` watchdog stops workers without new progress (default 900 seconds). A `partial` result means some checks were skipped; it is **not** full GPU validation. Failures, timeouts, or no passed check exit nonzero. For matched loss/gradient, peak VRAM and throughput comparisons of the actual execution options, use `./kai verify cpt --json verify.json` (execution groups by default; `--checks parallel` is opt-in for distributed strategy comparisons). See the [Verify reference](docs/reference/cli-reference.md#verify).

The acceptance tool itself can be self-tested on CPU:

```bash
./kai doctor --device cpu --gpu-smoke --output cpu-smoke.json
```

#### Optional: backups and metrics

```bash
# Private Hugging Face checkpoint backups
hf auth login
export HF_CHECKPOINT_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO

# Weights & Biases
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=YOUR_PROJECT
```

### 2. Shared directories and training concepts

The examples below use:

```bash
WORK_DIR="$PWD/work"
MODEL="Qwen/Qwen3.5-0.8B" # Example for rapid validation; select a compatible Dense model or local snapshot.
mkdir -p "$WORK_DIR/data/raw" "$WORK_DIR/private" "$WORK_DIR/runs"
```

Replace `WORK_DIR` with persistent storage that has enough space. Put original CPT TXT files in `$WORK_DIR/data/raw`, cleaned and prepared outputs under `$WORK_DIR/data`, private SFT/RL source data in `$WORK_DIR/private`, and training outputs under `$WORK_DIR/runs`. Use only data you are authorized to train on, and retain source, version, and review records.

All three stages follow the same rhythm:

```text
Prepare data → split and check with prepare → dry-run preflight → plan/train → evaluate on the same questions
```

Shared options:

| Option | Purpose |
| --- | --- |
| `--data DIR` | Use the directory created by `prepare` |
| `--output DIR` | Set the run directory; an existing directory gets a new `run-NNNN/` child |
| `--model MODEL` | Select the base model or local weights |
| `--max-length N` | Token limit for each CPT window or SFT conversation (CPU/CUDA default: 4096) |
| `--validation-windows N` | Maximum deterministic, length-stratified validation rows (default: 128) |
| `--validation-config PATH` | Opt into [multi-level, multi-dataset validation](docs/reference/validation.md) from YAML |
| `--batch-size N` | Examples processed at once per GPU |
| `--packing {off,bfd}` / `--token-budget N` | Opt in to isolated variable-length packing or padded token-budget batches; see [the packing guide](docs/reference/variable-length.md) |
| `--gradient-accumulation N` | Accumulate multiple batches before each optimizer update |
| `--optimizer NAME` | For example `adafactor`, `adamw`, `muon`, `lion`, or `mix` |
| `--mixed-precision MODE` | For example `bf16`; use `auto` when compatibility is uncertain |
| `--parallelism MODE` | Multi-GPU mode such as `ddp` or `fsdp2` |
| `--epochs N` / `--max-steps N` | Full passes through the data or a cap on total optimizer updates |
| `--eval-every N|auto` | Periodic validation interval; `auto` calibrates to about 5% overhead, `0` keeps only initial/final validation |
| `--save-best` | Keep a verified best checkpoint; optionally smooth selection with `--best-loss-ema` |
| `--resume CHECKPOINT` | Continue the same stage and prepared data with optimizer state |
| `--init-full RUN_DIR` | Start a new stage or a new CPT data batch from completed weights with a fresh optimizer |

See the [command reference](docs/reference/cli-reference.md) for defaults and all options.

<a id="cpt"></a>

## 1. CPT: continued pretraining

CPT continues pretraining on continuous text that has not been formatted as instructions or dialogue. It does not apply a chat template. SFT instead uses instruction or dialogue data and can be run directly if you only need to adjust model responses.

### 1.1 Prepare the text data

The current `clean` and `prepare cpt` filters are designed for Traditional Chinese corpora: `clean --min-han-ratio` defaults to 0.3 and still requires Han characters in each paragraph; `prepare cpt` requires at least 12 Han characters per document, and both reject selected simplified characters. Pure English and other non-Han corpora cannot currently use this preparation pipeline directly.

Put one UTF-8 TXT file per book or article in `$WORK_DIR/data/raw`, with unique filenames and at least two independent source families. The cleaning command reads that explicit folder and writes the cleaned corpus and manifest outside it. Existing JSONL can instead provide a unique `doc_id` and `text` on each line. Chapters from the same book must share a `family_id`.

```bash
./kai clean --input "$WORK_DIR/data/raw" \
  --output "$WORK_DIR/data/corpus.jsonl" \
  --manifest "$WORK_DIR/data/corpus-clean.json" --preview

./kai prepare cpt --input "$WORK_DIR/data/corpus.jsonl" \
  --output "$WORK_DIR/data/cpt" --preview
```

- `clean --preview`: inspect what was removed from the source text.
- `prepare --preview`: inspect train and validation samples.
- `--overwrite`: explicitly replace existing outputs.
- `--check`: verify existing outputs without rebuilding.

For books mixed with anthologies, `clean --containment-mode auto` excludes high-confidence duplicates while preserving raw TXT files. When expanding a corpus, pass the earlier split directory to `prepare cpt --keep-validation`. Combine `--tokenizer`, `--validation-families` and `--validation-tokens` to balance validation families by actual body token count. See [automatic deduplication and validation expansion](docs/data-formats.md#automatic-deduplication-and-validation-expansion).

CPT defaults to 4,096-token windows on CPU/CUDA. Long documents are split into consecutive windows during training, and context does not carry across windows. Existing prepared data can be reused. Resuming a checkpoint retains its original window size (for example 2,048), rather than changing it to 4,096.

### 1.2 Preflight

```bash
./kai prepare cpt --check --output "$WORK_DIR/data/cpt"

./kai train cpt --dry-run --kai --data "$WORK_DIR/data/cpt" \
  --model "$MODEL" --no-hf-upload
```

### 1.3 Plan and train

```bash
./kai plan cpt --kai --model "$MODEL" \
  --data "$WORK_DIR/data/cpt" --output "$WORK_DIR/runs/cpt"
```

When Plan prints **Recommended usage**, copy its entire generated `./kai train cpt ...` command into the terminal and run it. Keep the `CUDA_VISIBLE_DEVICES` prefix if present, and the chosen model, architecture, optimizer, precision, batch, accumulation and other runtime flags. Plan already includes your data and output paths (and selects a new child if the output exists). Use the actual printed output directory for subsequent stages. Set desired training duration or other measured options on Plan rather than overwriting its measured configuration afterwards.

If you configured `HF_CHECKPOINT_REPO` and `WANDB_PROJECT` above, training reads those environment variables; they need not appear in the generated command. You may append an explicit `--hf-repo OWNER/PRIVATE_MODEL_REPO` or `--wandb-project PROJECT` if needed; do not change the measured training flags without replanning.

**CPT continuation:** to continue the same data after interruption, reuse the original train command and supply `--resume` with its checkpoint. For a new prepared CPT data batch, keep the previous validation split when preparing it and use `--init-full` with the completed previous run; this inherits its architecture and weights but starts a fresh optimizer and data cursor. For example, after preparing `$WORK_DIR/data/cpt-next`:

```bash
./kai train cpt --data "$WORK_DIR/data/cpt-next" \
  --init-full "$WORK_DIR/runs/cpt" --output "$WORK_DIR/runs/cpt-next"
```

For a continuation, use the actual prior run path and its compatible measured runtime settings; do not add a new architecture preset just to override a checkpoint.

### 1.4 Validate and hand off to SFT

Check for finite loss and a reloadable checkpoint, and retain:

```text
run.json
summary.json
metrics.jsonl
checkpoint.pt
```

Once the SFT dataset is ready, pass the actual completed CPT run directory:

```bash
./kai train sft --data "$WORK_DIR/data/sft" \
  --init-full "$WORK_DIR/runs/cpt" \
  --output "$WORK_DIR/runs/sft-from-cpt"
```

Use `--init-full` for a new stage (or new CPT data batch). Use `--resume` only for the same stage and prepared data. Keep a direct-SFT baseline so you can tell whether CPT actually helps.

See the [CPT stage guide](docs/guides/training-stages.md#cpt) and [data formats](docs/data-formats.md) for details.

<a id="sft"></a>

## 2. SFT: supervised fine-tuning on demonstrations

**Purpose:** teach the model how to answer, ask follow-up questions, correct itself, follow formats, and maintain a persona with high-quality demonstrations. SFT is KAI's main dialogue-training stage.

**Use SFT when:**

- You want more natural Taiwanese Traditional Chinese dialogue.
- You want to establish or adjust KAI's persona.
- You want fewer refusals, evasions, format errors, or character breaks.
- You want to teach a specific response style.

### 2.1 Prepare reviewed conversations

Use one JSONL conversation per line with `family_id` and `messages`. An optional opening `system` message is allowed; subsequent `user` and `assistant` messages must alternate, and the conversation must end with `assistant`.

```json
{"family_id":"meeting-01","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

Notes:

- Provide clean `messages` only. **Do not add** Qwen special tokens such as `<|im_start|>` or `<|im_end|>` yourself; KAI applies the official chat template through the tokenizer.
- Only the final assistant answer and EOS contribute to loss.
- Overlength examples are rejected rather than silently truncated.
- Related rewrites should share a `family_id`, and train/validation families must remain disjoint.

### 2.2 Data route A: use your own conversations

```bash
./kai prepare sft --input "$WORK_DIR/private/dialogues.jsonl" \
  --reviewed --output "$WORK_DIR/data/sft" --preview

./kai prepare sft --check --output "$WORK_DIR/data/sft"
```

`--reviewed` means that you performed human review; it is not an automatic review. Record sources, versions, and usage permission separately.

### 2.3 Data route B: generate conversations with SFT Studio

When generating SFT data, include [multi-turn memory questions](docs/sft-studio.zh-TW.md#多輪對話記憶) that test recall after several turns, resistance to distractions, and the distinction between confirmed changes and withdrawn proposals.

Use `./kai sft-data design --pack mixed --limit 2` to preview social tasks and scripted orders. The [Studio guide](docs/sft-studio.zh-TW.md) covers local self-play, Magpie, review ranking, and turn-level overlap checks.

SFT Studio generates multi-turn conversations with OpenAI, Mistral, or Gemini, using KAI's character and an optional SillyTavern V2/V3 card. Credentials and the workspace stay outside the Git checkout by default:

- `~/.config/kai/sft-studio.env`, which must have mode `600`
- `~/.local/share/kai/sft-studio`

```bash
./kai sft-data init

# Edit the external secrets file and select models available to your accounts.
./kai sft-data doctor
./kai sft-data estimate
./kai sft-data generate --limit 2 --concurrency 2
./kai sft-data budget
./kai sft-data status
./kai sft-data quality
./kai sft-data review
./kai sft-data export \
  --output "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --min-families 2 --max-family-share 0.5 \
  --max-repeated-assistant-turns 0

./kai prepare sft \
  --input "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --reviewed --output "$WORK_DIR/data/sft-canary"
./kai prepare sft --check --output "$WORK_DIR/data/sft-canary"
```

Import a character card:

```bash
./kai sft-data import-card /path/to/card.png
```

`first_mes` stays character data, and prompt-override fields are not imported. Every generated conversation still requires human review. OpenAI usage is constrained by persistent input+output **token** quotas using KAI's stable local model-family policy: Astra/Sol models, including GPT-6.3 Astra and GPT-6.2 Sol, share 250,000; Terra/Luna models, including GPT-6 Luna and GPT-6.1 Terra, share 2,500,000. This local grouping is intentionally decoupled from the official Data Sharing model list; provider eligibility and billing remain authoritative. Mistral and Gemini are not subject to these quotas. Usage accumulates until manually reset with `./kai sft-data budget --reset ...`. This is not a dollar guarantee and only tracks calls recorded by KAI. See the [SFT Studio guide](docs/sft-studio.zh-TW.md) for full configuration.

Generator and user-simulator prompt rules are separate under `policy.generator.extra_rules` and `policy.user_simulator.extra_rules`; core safety policy remains shared and cannot be disabled.

Provider-exposed reasoning text/summaries and reasoning token counts are stored separately in the SQLite `calls` ledger and shown during `review`; they never enter SFT `messages` or exports. OpenAI Chat Completions generally exposes token counts, not raw chain-of-thought.

The first real canary is exactly **2 human-approved conversations from 2 independent families**. With the existing splitter this yields 1 train and 1 validation row. Export uses the strict v3 manifest and quality gate; `prepare sft` revalidates its checksum, provenance, reviewers, and gate. Training signatures bind the prepared manifest and Studio export hashes. Before release, seal the evaluation protocol, run paired `base/full` evaluation with `--prepared-data`, complete every blind-review label, then use `./kai release verify/approve/check`. The immutable release receipt is the final human approval marker; it does not deploy anything automatically. See the [SFT Studio guide](docs/sft-studio.zh-TW.md) for the complete canary and release commands.

### 2.4 Preflight

```bash
./kai train sft --dry-run --kai --data "$WORK_DIR/data/sft" \
  --model "$MODEL" --no-hf-upload
```

For SFT Studio data, replace `--data` with `$WORK_DIR/data/sft-canary`.

### 2.5 Plan and train

Keep at least two versions when possible: a direct-SFT baseline and an optional CPT+SFT run.

**Direct SFT:**

```bash
./kai plan sft --kai --model "$MODEL" \
  --data "$WORK_DIR/data/sft" --output "$WORK_DIR/runs/sft-direct"
```

Copy and run Plan's complete **Recommended usage** command, including any device-visibility prefix and the measured flags. Plan already includes the selected paths. Optional HF/W&B settings are read from the environment or can be appended as described in CPT.

**CPT + SFT (inherit the completed checkpoint):**

```bash
./kai train sft --data "$WORK_DIR/data/sft" \
  --init-full "$WORK_DIR/runs/cpt" \
  --output "$WORK_DIR/runs/sft-from-cpt" \
  --epochs 1
```

### 2.6 Resume and evaluate

Same-stage resumption requires the same data, base model, architecture, and compatible hyperparameters. Reuse the actual train command for the interrupted run, add `--resume "$WORK_DIR/runs/sft-from-cpt/checkpoint.pt"` (replace this path with the actual checkpoint), and optionally replace `--output` with a new run directory. Keep the existing architecture and execution settings; extend the total epochs or steps only where appropriate for the recorded schedule.

Evaluate:

```bash
./kai eval --device cuda --full-run "$WORK_DIR/runs/sft-direct" \
  --output "$WORK_DIR/runs/eval-sft-direct"

./kai eval --device cuda --full-run "$WORK_DIR/runs/sft-from-cpt" \
  --output "$WORK_DIR/runs/eval-sft-from-cpt"
```

Compare the stock model, direct SFT, and CPT+SFT with identical prompts and decoding settings, followed by human blind review. Training loss alone is not acceptance.

For a Studio canary, preregister the protocol and bind evaluation to the exact prepared data:

```bash
./kai eval --write-seal "$WORK_DIR/runs/eval-canary-seal.json" --profile quick
./kai eval --device cuda --full-run "$WORK_DIR/runs/sft-canary" \
  --prepared-data "$WORK_DIR/data/sft-canary" \
  --seal "$WORK_DIR/runs/eval-canary-seal.json" --profile quick \
  --output "$WORK_DIR/runs/eval-sft-canary"
```

Complete all labels in `review.jsonl`, rerun with `--report-only`, then verify and approve the artifact chain with `./kai release`.

See the [SFT stage guide](docs/guides/training-stages.md#sft) and [dialogue data and evaluation](docs/guides/paired-evaluation.md) for details.

<a id="chat"></a>

### 2.7 Chat with a saved checkpoint

Install the optional Gradio UI, then serve an SFT checkpoint directly:

```bash
uv pip install -r training/requirements-chat.txt
./kai chat --checkpoint "$WORK_DIR/runs/sft-direct" --device cuda
```

Open `http://127.0.0.1:7860`. The interface stays on loopback by default; `--share` explicitly creates a public Gradio link. `--host 0.0.0.0` exposes the UI beyond loopback and should only be used on a trusted network. `--checkpoint` accepts a checkpoint file or run directory. A directory prefers `checkpoint.pt`; pass `checkpoint.best.pt` explicitly to chat with the best saved weights.

The loader rebuilds the architecture recorded in the checkpoint and restores its FP32 weights without creating an optimizer. The original base snapshot or pinned Hub revision must still be available for model configuration and tokenizer files. Use an SFT checkpoint for dialogue; CPT checkpoints are not chat-tuned. `--device cpu` supports small local tests, while `--device auto` selects CUDA when available. On a multi-GPU host, choose one GPU with `CUDA_VISIBLE_DEVICES`; the UI serves one model on one device.

Generation defaults are exposed as UI controls: `--max-new-tokens`, `--temperature` (`0` is greedy), and `--top-p`. `--system-prompt` prepends a system message, and `--seed` makes repeated requests reproducible. The correctness-oriented loader keeps FP32 master weights and replays recorded CUDA autocast, so budget GPU memory accordingly.

<a id="rl"></a>

## 3. RL: RLOO/RLVR with verifiable answers

**Purpose:** reward only answers with objective, independently reproducible ground truth, then use that signal to improve correctness. Open-ended role-play and value judgments are not suitable for this reward directly.

**Use RL when:**

- You already have a working SFT model.
- Tasks have unique or clearly verifiable answers.
- Examples include arithmetic, format extraction, rule checks, or exact-answer QA.

If the problem is unnatural dialogue or an unstable persona, return to SFT data instead of adding RL.

### 3.1 Prepare verifiable tasks

Each line contains `prompt`, an `answer`, and `family_id`:

```json
{"family_id":"arithmetic-01","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

Related variants share a family, and evaluation questions must not enter training. The default `--verifier exact` compares the decoded answer with `answer` after trimming surrounding whitespace. For structured answers, use `--verifier json`: both sides must be one strict JSON object with unique keys, and comparison checks fields and JSON types (`true`, `1`, and `1.0` are different). Test positive, negative, and formatting edge cases first.

### 3.2 Split, check, and preflight

RL has no `plan` subcommand. `--init-full` must point to a completed full-parameter Dense SFT run, not the KAI direct-SFT checkpoint above. If needed, create a separate compatible Dense SFT reference run: plan SFT **without** `--kai`, using `--output "$WORK_DIR/runs/sft-dense"`, then copy its Recommended usage command. Use that actual completed run for RL.

```bash
./kai prepare rl --input "$WORK_DIR/private/rl.jsonl" \
  --output "$WORK_DIR/data/rl" --preview

./kai prepare rl --check --output "$WORK_DIR/data/rl"

./kai train rl --dry-run --data "$WORK_DIR/data/rl" \
  --init-full "$WORK_DIR/runs/sft-dense" --no-hf-upload
```

For offline zh-TW code-update tasks with JSON answers, generate and replay-audit the source before splitting:

```bash
./kai rl-data generate --output "$WORK_DIR/private/rl-code.jsonl" \
  --families 40 --variants 2
./kai rl-data check --input "$WORK_DIR/private/rl-code.jsonl"
./kai prepare rl --input "$WORK_DIR/private/rl-code.jsonl" --output "$WORK_DIR/data/rl-code"

./kai train rl --dry-run --data "$WORK_DIR/data/rl-code" \
  --init-full "$WORK_DIR/runs/sft-dense" --verifier json \
  --max-length 512 --max-new-tokens 32 --group-size 4 \
  --rollout-batch-size 4 --no-hf-upload
```

Use `--probe-groups N` to sample distinct training prompts from frozen SFT weights without updates, uploads, or a required output directory. It reports mixed/all-correct/all-wrong group counts, truncation, unique samples, and token totals so you can check whether the task has useful signal before a paid run.

### 3.3 Start with a small run

```bash
./kai train rl --data "$WORK_DIR/data/rl" \
  --init-full "$WORK_DIR/runs/sft-dense" \
  --output "$WORK_DIR/runs/rl" \
  --max-steps 20 --group-size 4 \
  --rollout-batch-size 4 --eval-every 5
```

This example caps updates at 20 and samples four answers per prompt. `--rollout-batch-size` draws up to that many answers concurrently within a group on CPU/CUDA; TPU requires 1. Groups whose samples are all correct or all incorrect produce no update, and `no_signal` is not completed training. `--eval-every N` runs greedy validation every N successful updates; RL defaults to 0, with initial and final validation still enabled.

### 3.4 Evaluate and know when to roll back

```bash
./kai eval --device cuda --full-run "$WORK_DIR/runs/rl" \
  --output "$WORK_DIR/runs/eval-rl"
```

Evaluate SFT and RL separately with identical prompts and decoding settings. Compare unseen-family accuracy, formatting, and human blind review, and retain an equal-budget SFT control.

Higher reward does not necessarily mean better quality. Roll back to SFT if readability, honesty, or general dialogue regresses. See the [RL stage guide](docs/guides/training-stages.md#rl) and [post-training branches](docs/research/stages/03-post-training.md) for details.

<a id="model-switches"></a>

## Model switches

KAI's architecture changes are optional and apply to the Qwen3.5 Dense text backbone. Combine the switches you want for CPT or SFT planning and training, or use `--kai` to enable the full preset. Omit all architecture switches to keep the stock Dense baseline.

| Improvement | What it does | Flag |
| --- | --- | --- |
| <a id="ple"></a>[N-gram PLE](docs/reference/architecture-lab.md#n-gram-ple-placement) | Uses shared two- and three-token lookups at the input, thinking-core start, and thinking-core end boundaries. | `--ple` |
| <a id="s0"></a>[S₀](docs/reference/architecture-lab.md#s0) | Train one zero-initialized recurrent state per Gated DeltaNet layer alongside the backbone. | `--s0` |
| <a id="block-attnres"></a>[Block AttnRes](docs/reference/architecture-lab.md#block-attnres) | Read earlier group updates at four-layer boundaries with a zero-initialized gate. | `--block-attnres` |
| <a id="esc"></a>[ESC](docs/reference/architecture-lab.md#esc) | Add the normalized input embedding before each layer’s first visit using a separate scalar initialized to zero. | `--esc` |
| <a id="gated-residual"></a>[Gated Residual](docs/reference/architecture-lab.md) | Gives the DeltaNet/Attention and MLP branches separate gates to control how much each writes back to the backbone. | `--gated-residual` |
| <a id="loop"></a>[Loop Transformer](docs/reference/dual-loop.md) | Runs two central cores one extra time each with shared weights and independent second-pass gates. | `--loop`; optional `--loop-layers N` |
| [LastKV](docs/reference/architecture-lab.md#lastkv) | Reuse the final full-attention layer's earlier KV history, with a learned blend for the preceding chunk. | `--lastkv-chunk-size N` (256 with `--kai`) |
| [MTP](docs/reference/mtp.md) | Trains the model to predict later tokens as well as the next token. It does not enable speculative decoding. | `--mtp` |

Use `--loop --loop-lora` for [Loop LoRA](docs/reference/dual-loop.md#loop-lora) on the second visit to every layer in both cores. The default rank is 8. Fresh runs also copy both RMSNorms per core layer for independent use on the second visit. Training still updates the full backbone.

Loop defaults to an 8-layer central core and adapts its position to the model config. `--loop-layers N` changes a fresh run's width in complete four-layer groups. Resume and evaluation restore the exact saved interval and PLE index rather than applying new defaults.

**Measure training cost:**

```bash
./kai bench-train --model "$MODEL" --device cuda --kai \
  --max-length 1024 --optimizer mix --mixed-precision auto --gdn-kernels off \
  --gradient-accumulation 2 --warmup 1 --repeats 3 --json architecture.json
```

This compares Dense against full KAI using the same pinned model and synthetic training batches. For execution optimizations use `./kai verify cpt --kai` (compatible execution groups automatically; distributed strategy checks are opt-in); neither result establishes model quality. See [architecture vs execution comparisons](docs/reference/cli-reference.md#verify).

Compare standard projection with several [CE chunk sizes](docs/reference/cli-reference.md#vocabulary-projection-and-cross-entropy) on two GPUs.

```bash
./kai bench-train --model "$MODEL" --parallelism mp \
  --lengths 1024 2048 --chunks 128 256 512
```

For the implementation, start with [the transformer forward pass](kai_model/forward.py) or the [repository map](docs/development/codebase.md).

<a id="guides"></a>

## Guides

- **Environment:** [Linux GPU setup](docs/guides/environment.md) · [CUDA kernels and wheels](docs/attention.md)
- **Data:** [Data formats](docs/data-formats.md) · [SFT Studio](docs/sft-studio.zh-TW.md) · [Dialogue data and evaluation](docs/guides/paired-evaluation.md)
- **Training:** [CPT, SFT, RL and QAT](docs/guides/training-stages.md) · [Commands and flags](docs/reference/cli-reference.md)
- **Evaluation:** [Compare with the original model](docs/research/stages/04-evaluation.md)
- **Performance:** [GPU ablations](docs/reference/cli-reference.md#verify) · [Multi-GPU and precision](docs/guides/multi-gpu.md) · [Optimizers and learning rates](docs/reference/optimizers.md) · [MTP](docs/reference/mtp.md)
- **Long runs:** [Private backups, time limits and resume](docs/guides/time-limits.md) · [Weights & Biases](docs/guides/wandb.md)

**Licensing:** Use data you have permission to train on. Third-party models and tools retain their own licenses. This repository does not currently include a project-wide license.

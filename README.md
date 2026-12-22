# KAI

**Adapt a language model to Taiwanese Traditional Chinese with your own data.**

**English** · [繁體中文](README.zh-TW.md) · [Quick start](#quick-start) · [Common options](#common-options) · [Guides](#guides) · [Model switches](#model-switches)

KAI starts from the text backbone of the [Qwen3.5-2B instruction model](https://huggingface.co/Qwen/Qwen3.5-2B). Use articles for continued pretraining (CPT), reviewed conversations for supervised fine-tuning (SFT), then compare against the original model. Dense is the default backbone for both planning and training. Use `--loop` to opt into [Loop](#loop). Both architectures train all text weights. This repository ships tools, not KAI weights or a corpus.

![KAI workflow: prepare data, train, evaluate and deploy](docs/assets/kai-workflow.svg)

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

<a id="model-switches"></a>
## Four model improvements

KAI adds four optional improvements to the Qwen3.5 text backbone. Add the flags you want to `./kai plan` or `./kai train`; you can combine them.

| Improvement | What it does | Flag |
| --- | --- | --- |
| <a id="ple"></a>[N-gram PLE](docs/architecture-lab.md#n-gram-ple-placement) | Uses shared two- and three-token lookups to add local phrase information after groups 1, 3, and 5 by default. | `--ple` |
| <a id="gated-residual"></a>[Gated Residual](docs/architecture-lab.md) | Gives the DeltaNet/Attention and MLP branches separate gates to control how much each writes back to the backbone. | `--gated-residual` |
| <a id="loop"></a>[Loop Transformer](docs/dual-loop.md) | Runs groups 3 and 4 one extra time each with shared weights. Each group has its own gate for the second pass. | `--loop` |
| [MTP](docs/mtp.md) | Trains the model to predict later tokens as well as the next token. It does not enable speculative decoding. | `--mtp` |

**Measure the runtime cost.** Each command uses the same explicitly selected model for stock Dense and the features enabled by its flags. Drop any flag to leave that feature off.

```bash
# Training: compare complete optimizer updates with all four features on.
./kai bench-train --model Qwen/Qwen3.5-2B --device cuda \
  --loop --ple --gated-residual --mtp \
  --max-length 128 --gradient-accumulation 2 --warmup 1 --repeats 3

# Inference: compare real generation with the three supported features on.
./kai bench-generate --model Qwen/Qwen3.5-2B --device cuda \
  --loop --ple --gated-residual --lengths 128 512 --new-tokens 64 --repeats 3
```

Training reports the percentage change in time per update and supervised tokens/s on matched synthetic batches. [Generation](docs/forward-speed.zh-TW.md) reports total generation time, generation tokens/s, and decode tokens/s. Both Dense and Loop support cached PLE decoding. Add `--mtp` to benchmark verified MTP drafts at batch size 1.

For the implementation, start with [the transformer forward pass](kai_model/forward.py) or the [repository map](docs/codebase.md).

<a id="guides"></a>

## Detailed guides

- **Environment:** [Linux GPU setup](docs/environment.md) · [CUDA kernels and wheels](docs/attention.md)
- **Training:** [Data formats](docs/data-formats.md) · [CPT, SFT, RL and QAT](docs/training-stages.md) · [Commands and flags](docs/cli-reference.md)
- **Evaluation and deployment:** [Compare with the original model](docs/stages/04-evaluation.md) · [Dense quantized export and CPU deployment](docs/training-stages.md#cpu)
- **Performance:** [Multi-GPU and precision](docs/multi-gpu.md) · [Optimizers and learning rates](docs/optimizers.md) · [MTP](docs/mtp.md)
- **Long runs:** [Private backups, time limits and resume](docs/time-limits.md) · [Weights & Biases](docs/wandb.md)
- **Project:** [Roadmap](ROADMAP.en.md)

**Licensing:** Use data you have permission to train on. Third-party models and tools retain their own licenses. This repository does not currently include a project-wide license.

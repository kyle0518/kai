# Lai

**Adapt a language model to Taiwanese Traditional Chinese with your own data.**

**English** · [繁體中文](README.zh-TW.md) · [Quick start](#quick-start) · [Common options](#common-options) · [Guides](#guides) · [Model switches](#model-switches)

Lai starts from the text backbone of the [Qwen3.5-2B instruction model](https://huggingface.co/Qwen/Qwen3.5-2B). Use articles for continued pretraining (CPT), reviewed conversations for supervised fine-tuning (SFT), then compare against the original model. [Loop](#loop) is the default planner architecture. Dense is the non-recurrent baseline. Both architectures train all text weights. This repository ships tools, not Lai weights or a corpus.

![Lai workflow: prepare data, train, evaluate and deploy](docs/assets/lai-workflow.svg)

## Quick start

### 1. Set up the environment

Use Bash on a Linux machine with an NVIDIA GPU. If you don't have uv, use the [official installer](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

```bash
git clone https://github.com/kyle0518/kai.git lai
cd lai
```

**Choose one install route.** If you have a causal-conv1d wheel, go to A. You can also [prebuild it](#build-causal-wheel) and then use A. For a direct install without a wheel, use B.

#### A. Install with a prebuilt wheel

If you already have the wheel, skip the build. Put the `.whl` and its matching `.whl.json` in `wheelhouse/`. `--causal-wheel` takes one `.whl` **file**, not a directory. If there are several versions, pass the exact filename.

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

<a id="build-causal-wheel"></a>
**Don't have a wheel and want to build it first?** On the build machine, enter the Lai checkout and activate a Python and CUDA PyTorch environment matching the training machine. You also need a compatible `nvcc` and C++ compiler. You don't need to run full Lai setup before building.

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
source .venv/bin/activate && ./lai doctor
```

Continue after `GPU environment checks passed`. To require working Gated DeltaNet acceleration, use `./lai doctor --require-gdn-kernels`. In a new terminal, activate `.venv` again; no reinstall is needed.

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
./lai clean --input "/path/to/your/txt-folder" --output data/corpus.jsonl --preview
./lai prepare cpt --input data/corpus.jsonl --output data/cpt --preview
```

`clean --preview` shows what was removed; `prepare --preview` shows examples from both splits. Add `--overwrite` only to rebuild existing outputs, or `--check` to verify them. If you already have JSONL, skip cleaning and see the [data formats guide](docs/data-formats.md).

<a id="common-options"></a>
### 3. Plan and start training

#### Plan the run

Run the command printed under **Recommended usage**. The planner checks free VRAM on the visible GPUs and defaults to the pinned Qwen3.5-2B instruction model with Loop. It does not start a persistent training run. It uses short synthetic trials for throughput and, when prepared data is available, counts the real training tokens to estimate time for each timed layout.

```bash
./lai plan cpt --data data/cpt
```

| Option | When to use it |
| --- | --- |
| `--goal fit` / `--goal throughput` | Use `fit` (default) to see what runs with fewer GPUs. Use `throughput` when several GPUs are free and you want a shorter run; it prefers DDP if at least two compatible GPUs can each hold a full training replica. |
| `--data DIR` | Set the prepared data path in the recommended command, such as `data/cpt`. |
| `--output DIR` | Name the run directory. Leave it out of `plan` to get the first unused numbered path, such as `runs/cpt-01`. |
| `--model MODEL` | Start from a different compatible Qwen3.5 model or a local snapshot. |
| `--architecture ARCH` | Use `dense` for a non-recurrent baseline instead of the planner's default `loop`. |
| `--gated-residual` | Include the layer-level Attention/GDN and MLP residual gates in estimates and trials (Dense or Loop). |
| `--max-length N` | Set the token limit for each CPT window or SFT conversation. Shorten it if VRAM is tight. |
| `--batch-size N` | Set how many examples each GPU processes at once. |
| `--optimizer NAME` | Fix the optimizer, for example `adafactor` if memory is tight. |
| `--mixed-precision MODE` | Set compute precision explicitly, for example `bf16` on a compatible GPU. |
| `--parallelism MODE` | Evaluate only the specified multi-GPU layout, such as `ddp` or `fsdp2`. |

See the [GPU planner guide](docs/multi-gpu.md#plan-before-training) for how Lai chooses a layout.

#### Set training options manually

To run training without the planner, specify the settings directly. An existing output directory can be reused:

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --architecture loop \
  --data data/cpt --output runs/cpt-01 --optimizer adafactor \
  --max-length 1024 --mixed-precision auto
```

| Option | When to use it |
| --- | --- |
| `--data DIR` | Use the directory created by `prepare`, such as `data/cpt`. |
| `--output DIR` | If this path exists as a directory, a fresh run writes to a new `run-NNNN/` child and `--resume` writes to a new `resume-NNNN/` child. Previous files are untouched. |
| `--model MODEL` | Start from a different compatible Qwen3.5 model or a local snapshot. |
| `--architecture ARCH` | Choose `loop` or `dense` for a fresh run; the planner's recommendation already includes an architecture. |
| `--gated-residual` | Enable the [layer-level residual gates](#gated-residual); off by default. |
| `--max-length N` | Set the token limit for each CPT window or SFT conversation. Shorten it if VRAM is tight. |
| `--batch-size N` | Set how many examples each GPU processes at once. |
| `--optimizer NAME` | Fix the optimizer, for example `adafactor` if memory is tight. |
| `--mixed-precision MODE` | Set compute precision explicitly, for example `bf16` on a compatible GPU. |
| `--parallelism MODE` | Choose a specific multi-GPU layout, such as `ddp` or `fsdp2`. |
| `--gradient-accumulation N` | Combine more batches per optimizer update without increasing the per-GPU batch size. |
| `--epochs N` / `--max-steps N` | Set full passes through the data and, optionally, a cap on total optimizer updates. |
| `--resume CHECKPOINT_OR_REPO` | Continue the same stage from a local checkpoint or private Hugging Face repo, keeping optimizer state. [Resume guide](docs/time-limits.md) |
| `--init-full RUN_DIR` | Start [SFT from a completed CPT run](docs/training-stages.md#sft), keeping the weights and architecture but starting a fresh optimizer. |

See the [command reference](docs/cli-reference.md) for defaults and other options.

<a id="model-switches"></a>
## Four independent model switches

For a **fresh** CPT or SFT run, choose each feature separately. The planner defaults to Loop; direct training defaults to Dense when there is no checkpoint to inherit.

| Feature | On | Off | Where it acts |
| --- | --- | --- | --- |
| [N-gram PLE gated injection](#ple) | `--ple` | `--no-ple` (also the fresh default) | Reads one shared bigram/trigram table; adds a gated update after groups 1, 3 and 5 by default. Set other sites with `--ple-groups`. |
| [Backbone Gated Residual](#gated-residual) | `--gated-residual` | Leave out the flag (fresh default) | Gates both the Attention/GDN and MLP residual writes **inside each layer**. It is separate from both PLE and Loop gates. |
| [Gated Loop](#loop) | `--architecture loop` | `--architecture dense` | Visits groups 3 and 4 a second time **independently**, sharing weights and gating the second pass at each group's end. If PLE also reads group 3, it reads once after the passes merge. |
| [MTP](docs/mtp.md) | `--mtp` | `--no-mtp` (also the fresh default) | Trains Qwen’s extra future-token predictions from the final decoder state. It does not add decoder visits or turn on speculative generation. |

**All four on:**

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-all \
  --architecture loop --ple --gated-residual --mtp
```

To isolate an effect, change exactly one switch and hold model, data and training settings fixed. All four can be enabled for 24-layer CPT/SFT on CPU/CUDA; do not use pipelined MP with PLE or MTP. For `--resume`, keep the trained model settings. SFT initialized from CPT preserves the inherited Loop, Gated Residual and PLE. Pass `--mtp` again to continue training the inherited MTP branch; a new SFT stage can leave MTP off without changing the backbone.

**Reading the code:** start with [the actual transformer forward](lai_model/forward.py) and [model composition](lai_model/architecture.py). [Repository map](docs/codebase.md) explains where the model and training paths meet.


<a id="loop"></a>
## Loop

Loop repeats L8–L11 and L12–L15 separately and uses a zero-initialized gate at each boundary. It runs 32 layer visits versus 24 for Dense. A repeated layer keeps its original weights and gets its own decode cache. Full CPT/SFT, MP, cached unquantized evaluation, and speed tools are supported; the standard GGUF path, RL, QAT and TPU are not. See [Loop: design and commands](docs/dual-loop.md).

Use `./lai bench-train --device cuda` for full-update timing and `./lai bench-forward` for a single forward pass. To measure generation TPS from stock Qwen3.5 through Loop, N-gram PLE and Gated Residual, run `./lai bench-generate --device cuda --ple --gated-residual`.

<a id="gated-residual"></a>
## Gated Residual

`--gated-residual` adds separate Attention/GDN and MLP writeback gates to all 24 physical layers. Each token/channel uses `x + 2·sigmoid(a⊙n+b)⊙F(n)` instead of `x + F(n)`, where `n` is the existing RMSNorm output. Both vectors `a` and `b` start at zero, so the branch multiplier is exactly 1 at initialization. It does not replace RMSNorm, Qwen's native attention gates, or Loop's two inter-visit gates. Qwen3.5-2B gains 196,608 parameters but no additional layer visits.

```bash
./lai plan cpt --architecture dense --gated-residual --data data/cpt
./lai train cpt --architecture dense --gated-residual --data data/cpt --output runs/cpt-gated
./lai bench-train --device cuda --architecture dense --baseline-architecture dense --gated-residual
```

Use `--architecture loop` to combine both features. Prefix commands with `!` in a Kaggle notebook. To isolate gate overhead, use the same architecture for both benchmark runs. Supported for full CPT/SFT and unquantized `eval --full-run`, not RL, QAT, stock GGUF or TPU. Pass the same architecture and flag to `--resume`. SFT via `--init-full` inherits trained gates, or can opt in to new zero-initialized gates on existing Dense/Loop weights with a fresh optimizer.

<a id="guides"></a>

<a id="ple"></a>
### N-gram PLE (optional)

`./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ple --architecture loop --ple`

Train one shared pair of 65,536×64 exact bigram/trigram tables from the training split using the existing Qwen tokenizer. Each selected site has a separate contextual gate and residual projection. The default groups are **1, 3, and 5** (zero-based decoder indices L3/L11/L19); Loop reads group 3 once after its two-pass merge. Override the sites with `--ple-groups 1,3,5`. On the 2B model the default adds **9,961,472** parameters (19 MiB BF16 or 38 MiB FP32 weights, excluding the optimizer, gradients and index). Runs without `--ple` retain their original architecture.

Supports full CPT/SFT with 24-layer Dense or Loop on a single device, DDP, FSDP2 or serial MP. Pipelined MP, TPU, RL, QAT and GGUF export are not supported. The checkpoint includes the lookup index for resume and later SFT; `lai eval --full-run` restores PLE and compares with generation caches disabled.

## Detailed guides

- **Environment:** [Linux GPU setup](docs/environment.md) · [Kaggle](docs/kaggle-quick-reference.md) · [CUDA kernels and wheels](docs/attention.md)
- **Training:** [Data formats](docs/data-formats.md) · [CPT, SFT, RL and QAT](docs/training-stages.md) · [Commands and flags](docs/cli-reference.md)
- **Evaluation and deployment:** [Compare with the original model](docs/stages/04-evaluation.md) · [Dense quantized export and CPU deployment](docs/training-stages.md#cpu)
- **Performance:** [Multi-GPU and precision](docs/multi-gpu.md) · [Optimizers and learning rates](docs/optimizers.md) · [MTP](docs/mtp.md)
- **Long runs:** [Private backups, time limits and resume](docs/time-limits.md) · [Weights & Biases](docs/wandb.md)
- **Project:** [Roadmap](ROADMAP.en.md)

**Licensing:** Use data you have permission to train on. Third-party models and tools retain their own licenses. This repository does not currently include a project-wide license.

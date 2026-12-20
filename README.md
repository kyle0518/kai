# Lai

**Adapt a language model to Taiwanese Traditional Chinese with your own data.**

**English** · [繁體中文](README.zh-TW.md) · [Quick start](#quick-start) · [Guides](#guides)

Lai starts from the text backbone of the [Qwen3.5-2B instruction model](https://huggingface.co/Qwen/Qwen3.5-2B). Use articles for continued pretraining (CPT), reviewed conversations for supervised fine-tuning (SFT), then compare against the original model. [LoopRes](#loop) is the main architecture; Dense is available as a non-recurrent baseline. This repository ships tools, not Lai weights or a corpus.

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

**Running in separate Kaggle Notebook cells:**

1. Use `%cd /kaggle/working`, run `!git clone https://github.com/kyle0518/kai.git lai`, then use `%cd lai`. If you've cloned it already, just enter that directory.
2. Start the install cell with `%%bash`. Set `PATH` using the export command above, then run install route A or B.
3. In a new cell run `!.venv/bin/python lai doctor`. Separate `!` lines don't share `cd` or `source`. You can run other Lai commands with `!.venv/bin/python lai` too.

### 2. Prepare data

Start with UTF-8 articles or books from at least two independent sources, with one uniquely named `.txt` file per document. Replace the input path with your TXT folder:

```bash
./lai clean --input "/path/to/your/txt-folder" --output data/corpus.jsonl --preview
./lai prepare cpt --input data/corpus.jsonl --output data/cpt --preview
```

`clean --preview` shows what was removed; `prepare --preview` shows examples from both splits. Add `--overwrite` only to rebuild existing outputs, or `--check` to verify them. If you already have JSONL, skip cleaning and see the [data formats guide](docs/data-formats.md).

### 3. Plan and start training

```bash
./lai plan cpt --data data/cpt
```

Run the command printed under **Recommended usage**. The planner checks free VRAM on the visible GPUs and defaults to the pinned Qwen3.5-2B instruction model with LoopRes. It doesn't open your corpus or launch the full run; when comparing GPU layouts, it can run a short synthetic trial.

The default goal, `fit`, favors using fewer GPUs. Choose `--goal throughput` when several GPUs are available and you want to finish sooner. The planner prefers DDP only when at least two compatible GPUs can each fit a full training replica. See the [GPU planner guide](docs/multi-gpu.md#plan-before-training) and [command reference](docs/cli-reference.md).

## Next steps

- **Resume the same stage:** pass a checkpoint or private Hugging Face repo to `--resume`. Keep the data, code revision, and training settings. [Backups and resume](docs/time-limits.md)
- **Start SFT after CPT:** prepare the dialogue data and pass the completed CPT run directory to `--init-full`. SFT inherits the weights and architecture and starts a fresh optimizer. [SFT commands and data](docs/training-stages.md#sft)
- **Evaluate and deploy:** compare against the original model on the same examples. Use the supported Dense path for quantized export. [Evaluation and CPU deployment](docs/training-stages.md#cpu)

<a id="loop"></a>
## LoopRes

LoopRes runs the middle 12 layers three times, with the first and last six layers run once. Lai supports full-weight CPT, SFT, recurrent MTP, and unquantized evaluation on this path. LoopRes does not currently support native RL, quantized export, or TPU. See the [architecture and Dense baseline guide](docs/architecture-lab.md#loopres-design).

Run `./lai bench-generate --device cuda` to compare Dense and LoopRes time to first token and decoding. Caching is enabled by default for both models; use `--no-loopres-cache` to compare with uncached LoopRes. [Kaggle benchmark instructions](docs/kaggle-quick-reference.md#measure-dense-vs-loopres-generation-speed).

<a id="guides"></a>
## Detailed guides

- **Environment:** [Linux GPU setup](docs/environment.md) · [Kaggle](docs/kaggle-quick-reference.md) · [CUDA kernels and wheels](docs/attention.md)
- **Training:** [Data formats](docs/data-formats.md) · [CPT, SFT, RL and QAT](docs/training-stages.md) · [Commands and flags](docs/cli-reference.md)
- **Performance:** [Multi-GPU and precision](docs/multi-gpu.md) · [Optimizers and learning rates](docs/optimizers.md) · [MTP](docs/mtp.md)
- **Long runs:** [Private backups, time limits and resume](docs/time-limits.md) · [Weights & Biases](docs/wandb.md)
- **Project:** [Roadmap](ROADMAP.en.md)

**Licensing:** Use data you have permission to train on. Third-party models and tools retain their own licenses. This repository does not currently include a project-wide license.

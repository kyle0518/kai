# Kai

**Train small language models for Taiwanese Traditional Chinese conversation, then run them on a CPU.**

**English** · [繁體中文](README.zh-TW.md)

Kai is a research toolkit for preparing licensed datasets, full-parameter training, evaluating each stage, and exporting a GGUF model for llama.cpp. It provides code and guides, not trained Kai weights, training datasets, or a hosted chat service.

## Project status

- **Implemented:** full-parameter training of the Qwen3.5-2B text backbone (no vision branch or MTP), with dense and experimental shared-layer Loop Transformer configurations. The standard workflow runs in a regular CUDA-enabled PyTorch container. Choose one GPU, two-way layer splitting to fit weights, or single-node data parallelism with one full replica per GPU (CPT/SFT/QAT).
- **Verified offline:** a tiny mixed-attention Qwen3.5 ran CPT, SFT, RL, and QAT using the Loop workflow on CPU. The tests covered checkpoint resume, parity after expanding shared layers, cached decoding, and Q4_0 GGUF loading, generation, and benchmarking.
- **Not yet verified:** full-size 2B training on physical CUDA GPUs in this workflow. The memory estimates, quality improvements, and throughput are not measured 2B results.

## GPU container quick start

Start in a Linux container with **Python 3.12, pip, CUDA-enabled PyTorch** and a GPU assigned by your provider or Docker. Mount a writable persistent volume (examples use `/mnt/kai`). Kaggle, notebooks and TPU libraries are not required.

```bash
# Inside the container, from this checkout:
export HF_HOME=/mnt/kai/hf
./kai setup                            # install pinned dependencies, keeping the image’s torch
./kai doctor                           # verify CUDA, imports and a backward pass
./kai smoke --output /mnt/kai/runs/smoke
```

The smoke command runs **one actual full-parameter SFT update** on synthetic examples, downloading the pinned Qwen3.5-2B snapshot on first use. A green result is step 1 in `summary.json`, positive supervised tokens and finite loss; it is not a quality or throughput benchmark. To use an existing snapshot, add `--model /path/to/snapshot` (with weights and tokenizer); for disconnected runs export `HF_HUB_OFFLINE=1`. Setup can use a complete offline wheelhouse with `./kai setup --wheelhouse /path/to/wheels`.

### Train on your own data

After reviewing your conversations, prepare a split and train directly from the mounted volume. No dataset packaging, uploads, tokens for a compute service or job submission:

```bash
./kai prepare sft --input /mnt/kai/private/dialogues.jsonl --reviewed \
  --license 'replace with the actual source, version and training permission' --output /mnt/kai/data/sft
./kai train sft --data /mnt/kai/data/sft --output /mnt/kai/runs/sft \
  --max-length 512 --gradient-accumulation 4 --max-steps 100
```

### Select the multi-GPU strategy

| Need | How to launch | What each GPU holds |
| --- | --- | --- |
| One GPU | `CUDA_VISIBLE_DEVICES=0 ./kai train sft …` | Entire model |
| Model does not fit a single GPU | `CUDA_VISIBLE_DEVICES=0,1 ./kai train sft …` (default full method) | Different decoder layers; one process, two GPUs, not data parallel |
| More throughput when the model **fits each GPU** | `CUDA_VISIBLE_DEVICES=0,1,2,3 ./kai train sft --nproc 4 …` | Each rank trains a replica on a distinct microbatch; gradients synchronized with PyTorch DDP/NCCL |

```bash
# Two visible GPUs, two workers, one global checkpoint.
CUDA_VISIBLE_DEVICES=0,1 ./kai train sft --nproc 2 --data /mnt/kai/data/sft \
  --output /mnt/kai/runs/sft-ddp --batch-size 1 --gradient-accumulation 4 --max-steps 100
```

To check two data-parallel GPUs before preparing real data: `CUDA_VISIBLE_DEVICES=0,1 ./kai smoke --nproc 2 --output /mnt/kai/runs/smoke-ddp`.

Global batch size is `N × batch-size × gradient-accumulation` (8 examples above, except the tail). DDP does **not** pool GPU memory. Exact resume needs the same world size and settings. Inspect `hardware.backend`, `signature.world_size`, and per-rank token counts in `metrics.jsonl`. To use your own launcher: `torchrun --standalone --nproc-per-node=2 ./kai train sft --ddp …`. Do not combine the two launchers. DDP supports CPT/SFT/QAT on a single node, not RL or experimental MoE. RL may still use two-way full-model layer splitting. Ordinary non-DDP adapters use GPU 0.

- **Size the job first:** Kai does not silently fall back to CPU or adapters. Use a short **representative** run before a long job: peak memory and speed depend on sequence length. Full checkpoints are about 7 GiB for the 2B text model; allow space for two copies during atomic replacement, plus the model cache.
- **Continue the same stage:** repeat the same command with a **new** `--output`, add `--resume /mnt/kai/runs/sft/checkpoint.pt`, and raise the absolute step cap/epochs if needed. Preserve the original data, training settings, model and code revision; old-revision checkpoints may not resume after source changes.
- **Start a different stage:** use a completed run directory with `--init-full /mnt/kai/runs/sft` rather than `--resume`. The next stage inherits weights/architecture, not optimizer state.
- **Ready for books?** See the [TXT → CPT → SFT walkthrough](README.zh-TW.md#cpt), [container launch example and acceptance checks](README.zh-TW.md#start), or run `./kai --help`. [Kaggle/TPU](docs/kaggle-cli.md) remains an optional integration; it is not used by this entry point.

## Training roadmap

| Stage | Goal | Data | Advance when |
| --- | --- | --- | --- |
| [01 · Continued pretraining](README.zh-TW.md#cpt) | Improve Taiwanese Traditional Chinese vocabulary and prose | One licensed document per JSONL line; group related documents by source | CPT plus SFT beats direct SFT on the same held-out tasks |
| [02 · Supervised fine-tuning](README.zh-TW.md#sft) | Learn natural answers and handle multi-turn corrections | Reviewed conversations in `messages` format; only the last assistant answer is supervised | Unseen conversations improve without more unsupported guesses |
| [03 · Reinforcement learning](README.zh-TW.md#rl) | Improve objectively checkable answers | Pairs of prompts and exact answers, with related variants grouped | Held-out exact-match accuracy beats the SFT checkpoint |
| [04 · Quantization-aware training](README.zh-TW.md#qat) | Recover quality lost to 4-bit quantization | Representative reviewed conversations with separate evaluation data | Exported QAT GGUF beats the same quantization applied to the parent checkpoint |
| [05 · CPU export and evaluation](README.zh-TW.md#cpu) | Produce and test a standalone GGUF | A verified checkpoint and its run metadata; no new training data | Measured quality, memory, and latency meet your target |

For the leanest baseline, start with dense SFT and export it with post-training quantization. Add other stages only if the comparisons show a benefit. The [Traditional Chinese guide](README.zh-TW.md) includes per-stage schemas, preparation and training commands, and acceptance checks.

## Architecture and evaluation

The dense model is the reference. In the default Loop experiment, layers 8–11 run twice with shared weights: 24 physical layers execute 28 layer passes. Export expands the repetitions into separate layers so standard runtimes can use independent cache state. Compare both quality at equal training exposure and deployment cost at equal compute budgets; sharing weights in training does not mean exporting fewer parameters. Top-1 MoE is an adapter-only experiment, not part of the full-parameter workflow.

- [Architecture experiments](docs/architecture-lab.md)
- [Training decisions and memory estimates](docs/training-decisions.md)
- [SFT data and evaluation protocol](docs/sft-data-eval.md)
- [Evaluation and release checks](docs/stages/04-evaluation.md)
- [CPU baseline for the upstream 2B model](docs/baseline.md) (not a Kai or Loop benchmark)

## Contributing

For a reproducible report, include the commit, training stage, architecture, environment, accelerator, and smallest failing command. For behavior changes, explain the expected difference and include a test or a controlled before/after comparison. Keep train and validation sources distinct and name the baseline you compare against. Do not attach secrets, private transcripts, raw training data, or checkpoints to issues or pull requests.

## Data and licensing

Use data you created or have permission to train on and upload to your compute provider. The included examples demonstrate formats; they are not a training corpus. Upstream models, data, and tools retain their respective terms. This repository does not currently include a project-wide license grant; do not assume that source visibility alone permits reuse or redistribution.

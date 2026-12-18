# Kai

**Train small language models for Taiwanese Traditional Chinese conversation, then run them on a CPU.**

**English** · [繁體中文](README.zh-TW.md)

Kai is a research toolkit for preparing licensed datasets, full-parameter training, evaluating each stage, and exporting a GGUF model for llama.cpp. It provides code and guides, not trained Kai weights, training datasets, or a hosted chat service.

## Project status

- **Implemented:** full-parameter training of the Qwen3.5-2B text backbone (no vision branch or MTP), with dense and experimental shared-layer Loop Transformer configurations. The standard workflow targets two Kaggle T4 GPUs; the optional TPU path currently uses a single TPU device, not eight-way training.
- **Verified offline:** a tiny mixed-attention Qwen3.5 ran CPT, SFT, RL, and QAT using the Loop workflow on CPU. The tests covered checkpoint resume, parity after expanding shared layers, cached decoding, and Q4_0 GGUF loading, generation, and benchmarking.
- **Not yet verified:** full-size 2B training on Kaggle's dual T4s. The memory estimates, quality improvements, and throughput are not measured 2B results.

## Quick start: one training step

Requires Python 3.12, a Kaggle account, and access to Kaggle GPU acceleration. Run these commands from the checkout. The built-in examples only test the training path; they are not a production dataset.

```bash
python3 -m pip install -r training/requirements-cli.txt
kaggle auth login
U='your-kaggle-username'
python3 -m training.kaggle_cli build --kernel "$U/kai-sft-check" \
  --method full --architecture loop --loop-init damped --output runs/smoke
kaggle kernels push -p runs/smoke --accelerator NvidiaTeslaT4
kaggle kernels status "$U/kai-sft-check"
# After the job completes:
kaggle kernels output "$U/kai-sft-check" -p runs/download
```

`build` only packages the notebook locally; `push` submits it and consumes accelerator quota when it runs. In the downloaded `train/summary.json`, check that step 1 completed with finite loss and nonzero supervised tokens. In `train/run.json`, check for `method=full`, matching trainable and total parameter counts, and two GPU partitions. Before scheduling a long run, repeat the test with representative sequence lengths and verify checkpoint space. See the [Kaggle CLI guide](docs/kaggle-cli.md) for real-data runs, TPU probes, and checkpoint resume.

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

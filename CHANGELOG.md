# Changelog

## Unreleased

- Raised the GPU Linux / CPU sequence default to 2,048 tokens for CPT windows and for SFT/QAT dialogues. Kept the default batch accumulation and uncapped one-epoch run. RL and hosted notebook defaults are unchanged.

- Added optional Muon and AdamW for full CPT, SFT and QAT on CPU/CUDA, keeping Adafactor as the default. Muon uses AdamW for parameters outside hidden Linear weights.

- Added optional training of the original Qwen3.5 predictor with `--mtp` / `--no-mtp` and a configurable auxiliary loss weight.

- Added opt-in wall-clock limits with a save/upload reserve and private Hugging Face backup of the independent resume checkpoint.

- Added the `./kai` command for setup, GPU diagnostics, data preparation, training, evaluation and CPU export on Linux.
- Added single-node data parallelism for CPT, SFT and QAT, plus a two-rank smoke test. Two-GPU full-model layer splitting remains available for memory-constrained runs.
- Moved stage recipes, data schemas and multi-GPU guidance out of the English and Traditional Chinese homepages. The [optional Kaggle guide](docs/kaggle-manual.zh-TW.md) remains available.

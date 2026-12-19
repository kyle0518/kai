# Changelog

## Unreleased

- Raised the GPU Linux / CPU sequence default to 2,048 tokens for CPT windows and for SFT/QAT dialogues. Kept the default batch accumulation and uncapped one-epoch run. RL and hosted notebook defaults are unchanged.

- Added optional Muon and AdamW for full CPT, SFT and QAT on CPU/CUDA, keeping Adafactor as the default. Muon uses AdamW for parameters outside hidden Linear weights.

- Added optional training of the original Qwen3.5 predictor with `--mtp` / `--no-mtp` and a configurable auxiliary loss weight.

- Added opt-in automatic checkpoint backups to a private Hugging Face model repo at normal completion, plus wall-clock limits with a save/upload reserve. Remote checkpoint paths are separated by training stage.

- Added the `./kai` command for setup, GPU diagnostics, data preparation, training, evaluation and CPU export on Linux.
- Added single-node data parallelism for CPT, SFT and QAT, plus a two-rank smoke test. Two-GPU full-model layer splitting remains available for memory-constrained runs.
- Moved stage recipes, data schemas and multi-GPU guidance out of the English and Traditional Chinese homepages. The [optional Kaggle guide](docs/kaggle-manual.zh-TW.md) remains available.

# Changelog

## Unreleased

- Add optional Weights & Biases monitoring that appends optimizer-step metrics to the same run when continuing from a checkpoint.

- Require an explicit base model for fresh training. Pin Hub models to a commit and inherit the recorded model and revision on resume or stage transfer.
- Use native PyTorch SDPA by default on CUDA and provide an opt-in backward check for local Gated DeltaNet kernels (FLA and causal-conv1d).

- Raised the GPU Linux / CPU sequence default to 2,048 tokens for CPT windows and for SFT/QAT dialogues. Kept the default batch accumulation and uncapped one-epoch run. RL and hosted notebook defaults are unchanged.

- Added optional Muon and AdamW for full CPT, SFT and QAT on CPU/CUDA, keeping Adafactor as the default. Muon uses AdamW for parameters outside hidden Linear weights.

- Added optional training of the original Qwen3.5 predictor with `--mtp` / `--no-mtp` and a configurable auxiliary loss weight.

- Added opt-in automatic checkpoint backups to a private Hugging Face model repo at normal completion, plus wall-clock limits with a save/upload reserve. Remote checkpoint paths are separated by training stage.

- Added the `./kai` command for setup, GPU diagnostics, data preparation, training, evaluation and CPU export on Linux.
- Default CUDA training now uses a single GPU. Choose `--split-model` explicitly for two-GPU full-model layer splitting or `--nproc N` for single-node data parallelism.
- Moved stage recipes, data schemas and multi-GPU guidance out of the English and Traditional Chinese homepages. The [optional Kaggle guide](docs/kaggle-manual.zh-TW.md) remains available.

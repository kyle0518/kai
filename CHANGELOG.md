# Changelog

## Unreleased

- Added the `./kai` command for setup, GPU diagnostics, data preparation, training, evaluation and CPU export on Linux.
- Added single-node data parallelism for CPT, SFT and QAT, plus a two-rank smoke test. Two-GPU full-model layer splitting remains available for memory-constrained runs.
- Moved stage recipes, data schemas and multi-GPU guidance out of the English and Traditional Chinese homepages. The [optional Kaggle guide](docs/kaggle-manual.zh-TW.md) remains available.

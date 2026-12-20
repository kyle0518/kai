#!/usr/bin/env bash
# Lightweight CPU-only development. No cloud authentication or model downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m unittest training.test_cli training.test_prepare_stage training.test_prepare_sft
printf '%s\n' 'Ready: source .venv/bin/activate && ./lai --help' \
  'For training, use GPU Linux with CUDA-enabled PyTorch and run ./lai setup.'

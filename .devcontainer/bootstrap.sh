#!/usr/bin/env bash
# Lightweight Codespaces setup. No Kaggle auth, uploads, model downloads or training.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip --disable-pip-version-check install -r training/requirements-cli.txt
.venv/bin/python -m unittest training.test_prepare_stage training.test_prepare_sft \
  training.test_kaggle_cli training.test_stage_jobs
printf '%s\n' 'Ready: source .venv/bin/activate' 'Authenticate separately with: kaggle auth login'

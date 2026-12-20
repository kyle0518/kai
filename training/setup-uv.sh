#!/usr/bin/env bash
# Install Lai into a checkout-local Python 3.12 environment on Linux.
set -euo pipefail
caller=$PWD
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
die() { printf '%s\n' "$*" >&2; exit 1; }
usage='Usage: bash training/setup-uv.sh [--cpu | --causal-wheel PATH]'

backend=''
causal_wheel=''
while (( $# )); do
  case "$1" in
    -h|--help)
      printf '%s\n' "$usage" '  --causal-wheel PATH  Reuse this wheel; install all other packages normally.'
      exit 0 ;;
    --cpu) backend=cpu; shift ;;
    --causal-wheel)
      (( $# >= 2 )) && [[ -n "$2" ]] || die '--causal-wheel requires a path to a .whl file.'
      [[ -z "$causal_wheel" ]] || die 'Pass --causal-wheel only once.'
      causal_wheel=$2
      [[ "$causal_wheel" = /* ]] || causal_wheel=$caller/$causal_wheel
      shift 2 ;;
    *) die "$usage" ;;
  esac
done
if [[ -n "$causal_wheel" ]]; then
  [[ "$backend" != cpu ]] || die '--causal-wheel is for CUDA setup, not --cpu.'
  [[ "$causal_wheel" = *.whl && -f "$causal_wheel" ]] ||
    die "No .whl file at --causal-wheel path: $causal_wheel"
fi
command -v uv >/dev/null || die 'uv was not found. Install it first using the README.'

if [[ -z "$backend" ]]; then
  gpu=$(LC_ALL=C nvidia-smi 2>&1) ||
    die "Cannot see an NVIDIA GPU with nvidia-smi. Check GPU allocation and the driver. Details: $gpu"
  if [[ "$gpu" =~ CUDA[[:space:]]+Version:[[:space:]]*([0-9]+)\.([0-9]+) ]]; then
    major=${BASH_REMATCH[1]}
    minor=${BASH_REMATCH[2]}
  else
    die 'nvidia-smi did not report a CUDA version. Check the NVIDIA driver.'
  fi
  # These are published CUDA indexes for the version pinned in requirements.txt.
  # uv's generic auto mode can pick an index that lacks that exact version.
  if (( major >= 13 )); then
    backend=cu130
  elif (( major == 12 && minor >= 6 )); then
    backend=cu126
  else
    die "nvidia-smi reports CUDA $major.$minor. Lai's pinned PyTorch needs a driver reporting CUDA 12.6 or newer."
  fi
fi

if [[ ! -e .venv && ! -L .venv ]]; then
  uv venv --python 3.12 .venv
fi
if [[ ! -x .venv/bin/python || ! -f .venv/bin/activate ]] ||
   ! .venv/bin/python -c 'import sys; from pathlib import Path; sys.exit(not (sys.version_info[:2] == (3, 12) and Path(sys.prefix).samefile(".venv")))'; then
  die 'Existing .venv is not a working Python 3.12 environment. Move it aside (e.g. mv .venv .venv-old) and rerun setup.'
fi

torch_version=$(sed -n 's/^torch==//p' requirements.txt)
[[ "$torch_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die 'Expected one exact torch version in requirements.txt.'
printf 'Installing PyTorch %s (%s) into .venv\n' "$torch_version" "$backend"
# Also pin the wheel suffix so a previously installed CPU build is not kept for GPU.
uv pip install --python .venv/bin/python --torch-backend="$backend" -r requirements.txt "torch==$torch_version+$backend"
if [[ "$backend" != cpu ]]; then
  gpu_flags=(--uv)
  [[ -z "$causal_wheel" ]] || gpu_flags+=(--causal-wheel "$causal_wheel")
  .venv/bin/python training/gpu_kernels.py "${gpu_flags[@]}"
fi
printf '%s\n' 'Next in this terminal: source .venv/bin/activate'

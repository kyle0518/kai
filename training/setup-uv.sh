#!/usr/bin/env bash
# Install KAI into a checkout-local environment without mutating the host/image Python.
set -euo pipefail
script="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/setup_environment.py"
if command -v python3 >/dev/null; then
  exec python3 "$script" "$@"
elif command -v python >/dev/null; then
  exec python "$script" "$@"
elif command -v uv >/dev/null; then
  exec uv run --no-project --python 3.12 -- python "$script" "$@"
else
  printf '%s\n' 'Install uv first using the README.' >&2
  exit 1
fi

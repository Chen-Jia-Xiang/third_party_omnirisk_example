#!/usr/bin/env bash
# Run on Jetson after copying all wheels from the desktop. Never uses an index.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WHEELS_DIR="${1:-$ROOT_DIR/.cache/omnirisk-wheels}"
[[ $(uname -m) == aarch64 ]] || { echo 'This bundle is for Jetson ARM64 only'; exit 1; }
python3 -m venv --system-site-packages "$ROOT_DIR/.venv-omnirisk"
"$ROOT_DIR/.venv-omnirisk/bin/python" -m pip install --no-index --find-links "$WHEELS_DIR" \
  'numpy==1.24.4' 'scipy==1.10.1' 'torch==2.0.0+nv23.05' \
  'sympy==1.12' 'networkx==3.1' 'jinja2==3.1.4' 'filelock==3.13.1' 'typing_extensions==4.12.2'

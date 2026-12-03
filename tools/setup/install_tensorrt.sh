#!/usr/bin/env bash
# JetPack provides TensorRT; install only the offline torch2trt converter.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
PYTHON="$ROOT_DIR/.venv-omnirisk/bin/python"
"$PYTHON" -c 'import tensorrt; print(tensorrt.__version__)'
mkdir -p .cache/omnirisk-sources
tar -xzf .cache/omnirisk-wheels/torch2trt-v0.5.0.tar.gz -C .cache/omnirisk-sources
# Upstream imports torchvision in the test registry but never uses it there.
# OmniRisk supplies its own backbone; no torchvision operators are needed.
"$PYTHON" - <<'PY'
from pathlib import Path
p=Path('.cache/omnirisk-sources/torch2trt-0.5.0/torch2trt/module_test.py')
s=p.read_text()
assert s.count('torchvision') == 1, 'review upstream before applying import-only patch'
p.write_text(s.replace('import torchvision\n',''))
PY
"$PYTHON" -m pip install --no-index --find-links .cache/omnirisk-wheels packaging==24.2
"$PYTHON" -m pip install --force-reinstall --no-index --no-deps --no-build-isolation .cache/omnirisk-sources/torch2trt-0.5.0

#!/usr/bin/env bash
# Must run on the deployment Jetson; engines are device/TRT-specific.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
mkdir -p models/tensorrt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PYTHON="$ROOT_DIR/.venv-omnirisk/bin/python"
"$PYTHON" - <<'PY'
import hashlib,json
from pathlib import Path
p=Path('.')
m=json.loads((p/'models/models.json').read_text())['checkpoint']
assert hashlib.sha256((p/m['path']).read_bytes()).hexdigest()==m['sha256']
PY
"$PYTHON" omnirisk/trt_transfer.py \
  --trial 1 --epoch 60 --dir models/tensorrt/omnirisk_trt.candidate.pth
"$PYTHON" tools/setup/check_tensorrt.py \
  models/tensorrt/omnirisk_trt.candidate.pth
mv models/tensorrt/omnirisk_trt.candidate.pth \
   models/tensorrt/omnirisk_trt.pth

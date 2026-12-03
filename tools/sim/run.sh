#!/usr/bin/env bash
# Source this checkout only; never source another OmniRisk workspace.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set +u
source "$ROOT_DIR/tools/setup/ros_env.sh"
set -u
cd "$ROOT_DIR"
exec "${OMNIRISK_PYTHON:-python3}" tools/sim/run.py "$@"

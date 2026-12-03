#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set +u
if [[ -f "$HOME/.sunray_env" ]]; then source "$HOME/.sunray_env"; fi
source "$ROOT_DIR/tools/setup/ros_env.sh"
set -u
exec python3 "$ROOT_DIR/tools/uav/launch.py" "$@"

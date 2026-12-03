#!/usr/bin/env bash
set -e
TASK_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$TASK_REPO_ROOT/tools/setup/ros_env.sh"
exec python3 "$TASK_REPO_ROOT/tools/uav/record_throws.py" "$@"

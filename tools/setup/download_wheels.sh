#!/usr/bin/env bash
# Run on the internet-connected desktop, not the UAV.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WHEELS_DIR="${1:-$ROOT_DIR/.cache/omnirisk-wheels}"
mkdir -p "$WHEELS_DIR"
curl -fL --retry 3 -C - -o "$WHEELS_DIR/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl" \
  'https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl'
python3 -m pip download --dest "$WHEELS_DIR" --platform manylinux2014_aarch64 \
  --python-version 38 --implementation cp --abi cp38 --only-binary=:all: \
  'numpy==1.24.4' 'scipy==1.10.1' 'sympy==1.12' 'networkx==3.1' \
  'jinja2==3.1.4' 'filelock==3.13.1' 'typing_extensions==4.12.2'

# torch2trt source and its build-time dependency for optional TensorRT conversion.
curl -fL --retry 3 -C - -o "$WHEELS_DIR/torch2trt-v0.5.0.tar.gz" \
  https://codeload.github.com/NVIDIA-AI-IOT/torch2trt/tar.gz/refs/tags/v0.5.0
python3 -m pip download --dest "$WHEELS_DIR" --only-binary=:all: --no-deps packaging==24.2

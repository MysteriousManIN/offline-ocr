#!/usr/bin/env bash
# Linux setup script (requires NVIDIA driver + CUDA toolkit for GPU acceleration)
# Usage: bash scripts/setup_linux.sh [t4|lite] [auto|cuda|cpu]
set -euo pipefail
cd "$(dirname "$0")/.."
PROFILE="${1:-t4}"
BACKEND="${2:-auto}"

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
sudo apt-get update
sudo apt-get install -y build-essential cmake git python3-venv "python${PY_VER}-venv" libreoffice || \
  sudo apt-get install -y build-essential cmake git python3-venv libreoffice

if [ -d /usr/local/cuda/bin ] && ! command -v nvcc >/dev/null 2>&1; then
  export PATH="/usr/local/cuda/bin:$PATH"
  export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda}"
fi

CUDA=OFF
if [ "$BACKEND" = "cuda" ] || { [ "$BACKEND" = "auto" ] && command -v nvcc >/dev/null 2>&1; }; then
  CUDA=ON
fi

mkdir -p src/runtime/bin/llama
if [ ! -x src/runtime/bin/llama/llama-server ]; then
  [ -d src/runtime/bin/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp src/runtime/bin/llama.cpp
  echo "Building llama.cpp (CUDA=$CUDA) into src/runtime/bin/llama/"
  CMAKE_CUDA_ARGS=()
  if [ "$CUDA" = "ON" ] && [ -n "${CUDAToolkit_ROOT:-}" ]; then
    CMAKE_CUDA_ARGS+=("-DCUDAToolkit_ROOT=$CUDAToolkit_ROOT")
  fi
  cmake -S src/runtime/bin/llama.cpp -B src/runtime/bin/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA="$CUDA" -DLLAMA_CURL=OFF "${CMAKE_CUDA_ARGS[@]}"
  cmake --build src/runtime/bin/llama.cpp/build --target llama-server -j"$(nproc)"
  cp -a src/runtime/bin/llama.cpp/build/bin/* src/runtime/bin/llama/
fi

if [ ! -x .venv/bin/python ] || [ ! -x .venv/bin/pip ]; then
  rm -rf .venv
  if ! python3 -m venv .venv 2>/dev/null || [ ! -x .venv/bin/pip ]; then
    rm -rf .venv
    python3 -m venv --without-pip .venv
    curl -fsSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python
  fi
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if [ ! -f .env ]; then
  sed -e 's/^APP_PLATFORM=.*/APP_PLATFORM=linux/' \
      -e 's#^LLAMA_SERVER_BIN=.*#LLAMA_SERVER_BIN=src/runtime/bin/llama/llama-server#' .env.example > .env
  if [ "$CUDA" = "OFF" ]; then
    sed -i 's/^GPU_LAYERS=.*/GPU_LAYERS=0/' .env
  fi
fi

.venv/bin/python download_models.py --profile "$PROFILE"
echo "Ready! Run: .venv/bin/python main.py"

#!/usr/bin/env bash
# Build llama.cpp for the best backend this machine has: CUDA (NVIDIA) → Vulkan → CPU.
# usage: ./setup.sh [--backend cuda|vulkan|cpu] [--dir ./llama.cpp]
set -euo pipefail

DIR="./llama.cpp"
BACKEND=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --dir) DIR="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

if [[ -z "$BACKEND" ]]; then
  if command -v nvcc >/dev/null && command -v nvidia-smi >/dev/null; then BACKEND=cuda
  elif command -v glslc >/dev/null && [[ -f /usr/include/vulkan/vulkan.h ]]; then BACKEND=vulkan
  else BACKEND=cpu; fi
fi
echo "→ backend: $BACKEND"

if [[ ! -d "$DIR" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$DIR"
fi

FLAGS=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF)
case "$BACKEND" in
  cuda)
    FLAGS+=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native)
    # CUDA 12.x only accepts host compilers up to gcc 13; newer distros ship gcc 14/15 by default.
    NVCC_MAJOR=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
    GCC_MAJOR=$(gcc -dumpversion | cut -d. -f1)
    if [[ "$NVCC_MAJOR" -lt 13 && "$GCC_MAJOR" -gt 13 ]]; then
      if command -v gcc-13 >/dev/null; then
        FLAGS+=(-DCMAKE_CUDA_HOST_COMPILER="$(command -v g++-13 || command -v gcc-13)")
        echo "→ CUDA $NVCC_MAJOR with gcc $GCC_MAJOR: using gcc-13 as the CUDA host compiler"
      else
        echo "CUDA $NVCC_MAJOR needs gcc ≤ 13 as host compiler: sudo apt install g++-13"; exit 1
      fi
    fi ;;
  vulkan) FLAGS+=(-DGGML_VULKAN=ON) ;;
  cpu) ;;
  *) echo "unknown backend $BACKEND"; exit 1 ;;
esac

BUILD="$DIR/build-$BACKEND"
cmake -S "$DIR" -B "$BUILD" "${FLAGS[@]}"
cmake --build "$BUILD" --config Release -j "$(nproc)" --target llama-cli llama-server llama-bench
echo "✓ built: $BUILD/bin/{llama-cli,llama-server,llama-bench}"

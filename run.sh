#!/usr/bin/env bash
# Chat with the model (cli) or serve an OpenAI-compatible API on :8080 (server), with the flags pick.py chose.
# usage: ./run.sh [cli|server] [QUANT] [-- extra llama.cpp args]
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-cli}"; shift || true
QUANT="$(python3 pick.py --quant)"
if [[ $# -gt 0 && "$1" != "--" ]]; then QUANT="$1"; shift; fi
[[ "${1:-}" == "--" ]] && shift
LLAMA="${LLAMA_CPP_DIR:-./llama.cpp}"
BIN="$LLAMA/build-cuda/bin"; [[ -x "$BIN/llama-cli" ]] || BIN="$LLAMA/build-vulkan/bin"; [[ -x "$BIN/llama-cli" ]] || BIN="$LLAMA/build-cpu/bin"
MODEL=$(ls "${MODELS_DIR:-./models}/qwen4/$QUANT"/*00001-of-*.gguf)
read -r -a FLAGS <<< "$(python3 pick.py --quant-name "$QUANT" --flags)"
echo "→ $BIN/llama-$MODE  $QUANT  ${FLAGS[*]} $*"
if [[ "$MODE" == server ]]; then
  exec "$BIN/llama-server" -m "$MODEL" "${FLAGS[@]}" --port "${PORT:-8080}" "$@"
else
  exec "$BIN/llama-cli" -m "$MODEL" "${FLAGS[@]}" "$@"
fi

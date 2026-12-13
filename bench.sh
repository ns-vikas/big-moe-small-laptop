#!/usr/bin/env bash
# Reproduce the video's numbers on your machine: CPU-only vs GPU with experts in RAM vs pick.py's placement.
# usage: ./bench.sh [QUANT]      → prints a Markdown table you can paste into results/RESULTS.md (PRs welcome)
set -euo pipefail
cd "$(dirname "$0")"
QUANT="${1:-$(python3 pick.py --quant)}"
LLAMA="${LLAMA_CPP_DIR:-./llama.cpp}"
MODEL=$(ls "${MODELS_DIR:-./models}/qwen4/$QUANT"/*00001-of-*.gguf)
read -r -a FLAGS <<< "$(python3 pick.py --quant-name "$QUANT" --flags)"
T=$(python3 -c "import pick;print(pick.physical_cores())")
NCMOE=40; for i in "${!FLAGS[@]}"; do [[ "${FLAGS[$i]}" == -ncmoe ]] && NCMOE="${FLAGS[$((i+1))]}"; done
COMMON=(-m "$MODEL" -t "$T" -p 512 -n 128 -r 3)
echo "## $(python3 -c "import pick;g=pick.gpu();print(g['name'] if g else 'CPU only')") · $(lscpu | sed -n 's/Model name: *//p') · $QUANT"
if [[ -x "$LLAMA/build-cpu/bin/llama-bench" ]]; then
  echo "### CPU only"; "$LLAMA/build-cpu/bin/llama-bench" "${COMMON[@]}" 2>/dev/null | grep '^|'
fi
if [[ -x "$LLAMA/build-cuda/bin/llama-bench" ]]; then
  echo "### GPU, all experts in RAM  vs  pick.py placement (-ncmoe $NCMOE)"
  "$LLAMA/build-cuda/bin/llama-bench" "${COMMON[@]}" -ngl 99 -ncmoe "40,$NCMOE" 2>/dev/null | grep '^|'
fi

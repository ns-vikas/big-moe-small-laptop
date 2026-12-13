#!/usr/bin/env bash
# Download only the quant that pick.py recommends for this machine (or the one you name).
# usage: ./download.sh [QUANT]     e.g. ./download.sh UD-IQ2_XXS
set -euo pipefail
cd "$(dirname "$0")"
QUANT="${1:-$(python3 pick.py --quant)}"
REPO=$(python3 -c "import json;print(json.load(open('models/qwen4-35b-a3b.json'))['hf_repo'])")
DEST="${MODELS_DIR:-./models}/qwen4"
if ! command -v hf >/dev/null; then
  echo "installing the Hugging Face CLI (pip install --user huggingface_hub)"; python3 -m pip install --user -q huggingface_hub
fi
echo "→ $REPO  $QUANT  →  $DEST"
hf download "$REPO" --include "$QUANT/*" --local-dir "$DEST"
echo "✓ $(ls "$DEST/$QUANT"/*00001-of-*.gguf)"

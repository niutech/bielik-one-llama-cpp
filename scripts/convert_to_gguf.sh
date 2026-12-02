#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 HF_MODEL_DIR OUTPUT.gguf [bf16|q8_0] [LLAMA_CPP_DIR]" >&2
  exit 2
fi
HF_MODEL_DIR="$1"
OUTPUT="$2"
OUTTYPE="${3:-bf16}"
LLAMA_CPP_DIR="${4:-./llama.cpp}"

case "$OUTTYPE" in
  bf16|BF16)
    GGUF_TYPE="bf16"
    ;;
  q8_0|Q8_0)
    GGUF_TYPE="q8_0"
    ;;
  *)
    echo "Unsupported outtype '$OUTTYPE'. Use bf16 or q8_0." >&2
    exit 2
    ;;
esac

CONVERTER="$LLAMA_CPP_DIR/convert_hf_to_gguf.py"
if [[ ! -f "$CONVERTER" ]]; then
  echo "Converter script not found: $CONVERTER" >&2
  exit 1
fi

PYTHON_BIN="$(command -v python3 || command -v python)"
"$PYTHON_BIN" "$CONVERTER" "$HF_MODEL_DIR" \
  --outfile "$OUTPUT" --outtype "$GGUF_TYPE"

echo "Converted to $OUTPUT ($GGUF_TYPE)"
echo "IMPORTANT: run 'bielik-one-llama-cpp check $OUTPUT' before serving."

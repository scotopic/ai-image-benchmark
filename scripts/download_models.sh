#!/bin/bash
# Batch-download all 7 models via huggingface-cli.
# Gated models (SD 3.5 Turbo, HiDream's LLaMA encoder) require accepting
# the license on huggingface.co and `huggingface-cli login` first.
set -uo pipefail

MODELS=(
  "black-forest-labs/FLUX.1-schnell"
  "black-forest-labs/FLUX.2-klein-4B"
  "stabilityai/stable-diffusion-3.5-large-turbo"
  "lodestones/Chroma1-HD"
  "Tongyi-MAI/Z-Image-Turbo"
  "Alpha-VLLM/Lumina-Image-2.0"
)

# Prefer new `hf` CLI (huggingface-hub >= 0.26), fall back to legacy name.
# If not on PATH, try running through `uv run` so the project venv is used.
if command -v hf >/dev/null 2>&1; then
  DL="hf download"
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL="huggingface-cli download"
elif command -v uv >/dev/null 2>&1; then
  DL="uv run hf download"
else
  echo "error: no hf / huggingface-cli / uv found on PATH" >&2
  exit 1
fi

failed=()
for m in "${MODELS[@]}"; do
  echo ""
  echo "=== $m ==="
  if $DL "$m"; then
    echo "OK: $m"
  else
    echo "FAILED: $m"
    failed+=("$m")
  fi
done

echo ""
if [ ${#failed[@]} -eq 0 ]; then
  echo "All models downloaded."
else
  echo "Failed downloads (check gating/HF ID):"
  printf '  - %s\n' "${failed[@]}"
  exit 1
fi

#!/bin/bash
# Delete downloaded model caches that are no longer needed.
# By default removes HiDream-I1-Full + Meta-Llama-3.1-8B-Instruct
# (~76 GB combined) since HiDream is no longer in the benchmark.
#
# Pass --all to also remove every image-bench model (full wipe).
# Pass --dry-run to list targets without deleting.

set -uo pipefail

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"

REMOVE_HIDREAM=(
  "models--HiDream-ai--HiDream-I1-Full"
  "models--meta-llama--Meta-Llama-3.1-8B-Instruct"
)

REMOVE_ALL=(
  "models--black-forest-labs--FLUX.1-schnell"
  "models--black-forest-labs--FLUX.2-klein-4B"
  "models--stabilityai--stable-diffusion-3.5-large-turbo"
  "models--lodestones--Chroma1-HD"
  "models--Tongyi-MAI--Z-Image-Turbo"
  "models--Alpha-VLLM--Lumina-Image-2.0"
)

dry_run=0
mode="hidream"
for arg in "$@"; do
  case "$arg" in
    --all)     mode="all" ;;
    --dry-run) dry_run=1 ;;
    -h|--help)
      echo "Usage: $0 [--all] [--dry-run]"
      echo "  (default)   remove HiDream + LLaMA 3.1 caches (~76 GB)"
      echo "  --all       additionally remove all 6 other benchmark models"
      echo "  --dry-run   show what would be deleted without deleting"
      exit 0
      ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

if [ "$mode" = "all" ]; then
  TARGETS=("${REMOVE_HIDREAM[@]}" "${REMOVE_ALL[@]}")
else
  TARGETS=("${REMOVE_HIDREAM[@]}")
fi

echo "HF cache: $HF_CACHE"
echo ""
total_bytes=0
existing=()
for t in "${TARGETS[@]}"; do
  path="$HF_CACHE/$t"
  if [ -d "$path" ]; then
    size=$(du -sk "$path" | awk '{print $1}')
    human=$(du -sh "$path" | awk '{print $1}')
    printf '  %-60s  %s\n' "$t" "$human"
    total_bytes=$((total_bytes + size))
    existing+=("$path")
  else
    printf '  %-60s  (not present)\n' "$t"
  fi
done

if [ ${#existing[@]} -eq 0 ]; then
  echo ""
  echo "Nothing to remove."
  exit 0
fi

total_human=$(awk -v kb="$total_bytes" 'BEGIN{
  u="KMGT"; i=0; s=kb;
  while (s >= 1024 && i < length(u)) { s/=1024; i++ }
  printf "%.1f%sB", s, substr(u,i,1)
}')

echo ""
echo "Total to free: ~$total_human"

if [ "$dry_run" = "1" ]; then
  echo "(dry-run) not deleting."
  exit 0
fi

printf "Proceed? [y/N] "
read -r answer
case "$answer" in
  y|Y|yes|YES) ;;
  *) echo "aborted."; exit 1 ;;
esac

for path in "${existing[@]}"; do
  echo "removing $path"
  rm -rf "$path"
done
echo "done."

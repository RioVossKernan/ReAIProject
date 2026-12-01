#!/bin/bash
# Download VLM weights into the Hugging Face cache on scratch, in a CPU job, so GPU
# jobs never spend GPU time downloading. Run on an Oscar login node:
#
#   oscar/vlm_download.sh [model ...]     # default: llava-hf/llava-onevision-qwen2-7b-ov-hf
#
# Needs the VLM image ($REAI_VLM_SIF: the `vlm` target via oscar/build_image.sh and
# oscar/build_sif.sh, or the official vLLM image, see oscar/README.md). Weights land in $REAI_HF_HOME (default
# /oscar/scratch/$USER/reai/hf). Scratch is purged after 30 days without access;
# re-run this if a job reports missing weights. Gated models need HF_TOKEN in
# $REAI_ENV_FILE.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

models=("$@")
(( ${#models[@]} )) || models=(llava-hf/llava-onevision-qwen2-7b-ov-hf)

mkdir -p "$REAI_HF_HOME"   # job.sbatch binds it only once it exists
cmd="set -e"
for m in "${models[@]}"; do
  [[ $m =~ ^[A-Za-z0-9._/-]+$ ]] || { echo "bad model id: $m" >&2; exit 2; }
  cmd="$cmd; python3 -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' $m"
done
cmd="$cmd; du -sh \$HF_HOME/hub/*"

exec "$here/submit.sh" -n vlm-download -g 0 -c 2 -m 8G -t 01:00:00 \
  --sif "$REAI_VLM_SIF" -- bash -c "$cmd"

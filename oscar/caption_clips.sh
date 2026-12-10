#!/bin/bash
# Caption every clip in the clip store that has no caption yet. Run on an Oscar
# login node from the repo checkout (it waits a few minutes for step 1):
#
#   oscar/caption_clips.sh [--limit N] [--source SOURCE]...
#
# 1. prepare (CPU job): list clips with no caption, split them into shards of
#    $CAPTION_SHARD and download their videos to <run dir>/shards/NNN/
# 2. caption (one GPU job per shard): vLLM + VLM_Model/eval/describe_clips.py with
#    the setup in World_Model/clipstore/captions.py, writing shards/NNN.notes.json
# 3. store (CPU job, after every caption job ends): save the notes to the
#    clip_captions table and print coverage
# Re-run it to caption new clips and any shard that failed: captioned clips are
# skipped, and VLM answers are cached in $CAPTION_CACHE, so redoing a shard is cheap.
# Progress: python -m World_Model.clipstore caption-status (or squeue -u $USER).
#
# Settings (environment, defaults in brackets):
#   CAPTION_PARTITION [gpu-debug]  CAPTION_GPU_TYPE [h100]  CAPTION_TIME [01:00:00]
#   CAPTION_SHARD [100] clips per GPU job; size it so a job ends well inside CAPTION_TIME
#   CAPTION_CPUS [2]  CAPTION_MEM [24G]  per GPU job (gpu-debug allows 8 CPUs, 96 GB in all)
#   CAPTION_CACHE [$REAI_SCRATCH/captions/cache]
#   REAI_ENV_FILE [~/.reai.env] clip store credentials
# Needs the VLM image, its torchcodec stub and the model weights: oscar/README.md,
# "Running the VLM" (oscar/vlm_download.sh Qwen/Qwen3-VL-32B-Instruct-FP8).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

prepare_args=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --limit|--source) prepare_args+=("$1" "$2"); shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

partition=${CAPTION_PARTITION:-gpu-debug}
gpu_type=${CAPTION_GPU_TYPE-h100}
cache=${CAPTION_CACHE:-$REAI_SCRATCH/captions/cache}
stub=$HOME/reai/stubs/torchcodec
export REAI_ENV_FILE=${REAI_ENV_FILE:-$HOME/.reai.env}
[[ -r $REAI_ENV_FILE ]] || { echo "clip store credentials not readable: $REAI_ENV_FILE" >&2; exit 1; }
[[ -e $REAI_VLM_SIF ]] || { echo "VLM image not found: $REAI_VLM_SIF (oscar/README.md)" >&2; exit 1; }
[[ -f $stub/__init__.py ]] || { echo "torchcodec stub missing: $stub (oscar/README.md)" >&2; exit 1; }
mkdir -p "$cache"

# Submit with oscar/submit.sh; print "<job id> <run dir>".
submit() {
  local out
  out=$("$here/submit.sh" --sbatch-arg=--parsable "$@")
  echo "$(head -n 1 <<<"$out" | cut -d';' -f1) $(sed -n 's/^run dir: //p' <<<"$out")"
}

prepare=$(printf ' %q' --shard-size "${CAPTION_SHARD:-100}" ${prepare_args[@]+"${prepare_args[@]}"})
read -r job work < <(submit -n caption-prepare -g 0 -c 4 -m 8G -t 01:00:00 -- \
  bash -c "python -m World_Model.clipstore caption-prepare \$REAI_RUN_DIR$prepare")
[[ -n ${job:-} ]] || { echo "could not submit the prepare job" >&2; exit 1; }
echo "prepare: job $job, $work"
while squeue -h -j "$job" 2>/dev/null | grep -q .; do sleep 15; done
state=$(sacct -n -X -j "$job" -o State | tr -d ' ')
[[ $state == COMPLETED ]] || { echo "prepare $state: see $work/slurm-$job.out" >&2; exit 1; }
grep 'clips to caption' "$work/slurm-$job.out"

shards=("$work"/shards/[0-9][0-9][0-9])
[[ -d ${shards[0]} ]] || { echo "nothing to caption"; exit 0; }

# The captioning setup; caption-store rejects notes made any other way.
ids=()
for shard in "${shards[@]}"; do
  read -r id _ < <(REAI_BINDS="$work,$cache,$stub:/usr/local/lib/python3.12/dist-packages/torchcodec" \
    submit -n "caption-$(basename "$shard")" -p "$partition" ${gpu_type:+--gpu-type "$gpu_type"} \
      -g 1 -c "${CAPTION_CPUS:-2}" -m "${CAPTION_MEM:-24G}" -t "${CAPTION_TIME:-01:00:00}" \
      --sif "$REAI_VLM_SIF" -- \
    env VLM_MODEL=Qwen/Qwen3-VL-32B-Instruct-FP8 \
      VLM_SERVE_ARGS='--override-generation-config {"repetition_penalty":1.1}' \
    bash oscar/vlm_job.sh python3 VLM_Model/eval/describe_clips.py \
      --clips "$shard" --out "$shard.notes.json" --cache_dir "$cache" --keep_going \
      --num_frames 30 --frame_size 0 --max_tokens 1024 --legend --strict --samples 3 \
      --sprites VLM_Model/eval/sprite_sheet.png)
  ids+=("$id")
done
echo "caption: ${#ids[@]} GPU jobs (${ids[*]})"

read -r store _ < <(REAI_BINDS=$work submit -n caption-store -g 0 -c 2 -m 8G -t 00:30:00 \
  --sbatch-arg="--dependency=afterany:$(IFS=:; echo "${ids[*]}")" -- \
  python -m World_Model.clipstore caption-store "$work/shards")
echo "store: job $store runs when they finish; its log ends with the coverage per source"

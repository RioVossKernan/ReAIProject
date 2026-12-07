#!/bin/bash
# Bakeoff step for one model: per-clip notes without and with the legend.
# Runs inside oscar/vlm_job.sh (which serves $VLM_MODEL and sets $REAI_RUN_DIR):
#
#   bash oscar/vlm_job.sh bash VLM_Model/eval/run_variants.sh <tag> <clips_dir> [describe_clips args]
#
# $VARIANTS picks the prompts (default "plain legend"; strict = STRICT prompt + legend;
# vote = strict sampled 3 times, kept where 2 agree; verify = strict, then a check pass;
# sprites = strict with the labeled sprite sheet before the frames).
set -euo pipefail
tag=$1 clips=$2
shift 2
for v in ${VARIANTS:-plain legend}; do
  case $v in
    plain) extra=() ;;
    legend) extra=(--legend) ;;
    strict) extra=(--legend --strict) ;;
    vote) extra=(--legend --strict --samples 3) ;;
    verify) extra=(--legend --strict --verify) ;;
    sprites) extra=(--legend --strict --sprites VLM_Model/eval/sprite_sheet.png) ;;
    sprites-vote) extra=(--legend --strict --sprites VLM_Model/eval/sprite_sheet.png --samples 3) ;;
    *) echo "unknown variant: $v" >&2; exit 2 ;;
  esac
  python3 VLM_Model/eval/describe_clips.py --clips "$clips" --frame_size 512 --num_frames 30 \
    --out "$REAI_RUN_DIR/${tag}_$v.notes.json" --cache_dir "$REAI_RUN_DIR/${tag}_$v.cache" \
    "${extra[@]}" "$@"
done

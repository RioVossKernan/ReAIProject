#!/bin/bash
# Batch body used by oscar/submit.sh: runs "$@" inside the team container.
# Resources come from submit.sh's sbatch flags; don't sbatch this directly.
set -uo pipefail
: "${REAI_SIF:?submit with oscar/submit.sh}" "${REAI_RUN_DIR:?}" "${REAI_REPO:?}"

cd "$REAI_RUN_DIR"
commit=$(git -C "$REAI_REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
git -C "$REAI_REPO" diff --quiet HEAD 2>/dev/null || commit="$commit-dirty"
gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd, - || true)

{
  echo "============================================"
  echo "job:        $SLURM_JOB_ID ($SLURM_JOB_NAME)"
  echo "node:       $(hostname)   partition: $SLURM_JOB_PARTITION"
  echo "cpus:       ${SLURM_CPUS_PER_TASK:-?}   mem: ${SLURM_MEM_PER_NODE:-?}M   gpus: $REAI_GPUS ${gpu_names:+($gpu_names)}"
  echo "repo:       $REAI_REPO @ $commit"
  echo "image:      $REAI_SIF"
  echo "run dir:    $REAI_RUN_DIR"
  echo "command:    $*"
  echo "started:    $(date -Is)"
  echo "============================================"
} | tee -a run_info.txt

# Sample GPU utilisation/memory every REAI_GPU_LOG_INTERVAL seconds.
monitor_pid=""
if (( REAI_GPUS > 0 )) && command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv -l "${REAI_GPU_LOG_INTERVAL:-30}" > "gpu_usage_$SLURM_JOB_ID.csv" &
  monitor_pid=$!
fi

nv=()
(( REAI_GPUS > 0 )) && nv=(--nv)
binds="$REAI_REPO:/app,$REAI_RUN_DIR${REAI_BINDS:+,$REAI_BINDS}"
envs="REAI_RUN_DIR=$REAI_RUN_DIR,PYTHONNOUSERSITE=1,PYTHONUNBUFFERED=1"
[[ -n ${CUDA_VISIBLE_DEVICES:-} ]] && envs="$envs,CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
# Crafter world generation depends on Python's hash seed; set it for reproducible episodes.
[[ -n ${PYTHONHASHSEED:-} ]] && envs="$envs,PYTHONHASHSEED=$PYTHONHASHSEED"
# Model weights cache (VLM jobs): bind it and point Hugging Face and vLLM at it.
# Only once the directory exists (oscar/vlm_download.sh creates it).
if [[ -n ${REAI_HF_HOME:-} && -d $REAI_HF_HOME ]]; then
  binds="$binds,$REAI_HF_HOME"
  envs="$envs,HF_HOME=$REAI_HF_HOME,VLLM_CACHE_ROOT=$REAI_HF_HOME/vllm"
  echo "hf cache:   $REAI_HF_HOME" | tee -a run_info.txt
fi

# Personal secrets (e.g. S3 keys) go in a private env file, never in the image.
envfile=()
if [[ -n ${REAI_ENV_FILE:-} ]]; then
  [[ -r $REAI_ENV_FILE ]] || { echo "REAI_ENV_FILE not readable: $REAI_ENV_FILE" >&2; exit 1; }
  envfile=(--env-file "$REAI_ENV_FILE")
  echo "env file:   $REAI_ENV_FILE (values not logged)"
fi

# --cleanenv keeps host modules/PYTHONPATH and ~/.local packages out of the container.
apptainer exec --cleanenv ${nv[@]+"${nv[@]}"} --bind "$binds" --pwd /app \
  ${envfile[@]+"${envfile[@]}"} --env "$envs" "$REAI_SIF" "$@"
status=$?

[[ -n $monitor_pid ]] && kill "$monitor_pid" 2>/dev/null
peak_rss=$(sstat --noheader --format=MaxRSS -j "$SLURM_JOB_ID.batch" 2>/dev/null | tr -d ' ')
{
  echo "============================================"
  echo "finished:   $(date -Is)   exit status: $status"
  echo "peak RSS:   ${peak_rss:-n/a} (batch step; run 'seff $SLURM_JOB_ID' after the job for the final figure)"
  echo "============================================"
} | tee -a run_info.txt
exit "$status"

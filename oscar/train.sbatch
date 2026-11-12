#!/bin/bash
#SBATCH --job-name=reai-dreamer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=reai-%j.out

set -euo pipefail
# Submit from the repository root. Override resources with sbatch flags.
repo=${REAI_REPO:-$SLURM_SUBMIT_DIR}
source "${REAI_VENV:-$HOME/.venvs/reai-dreamer}/bin/activate"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export XLA_PYTHON_CLIENT_PREALLOCATE=false

mode=${1:-pilot}
case "$mode" in
  pilot) steps=3000; ratio=32; save_every=60 ;;
  train) steps=1100000; ratio=512; save_every=300 ;;
  *) echo 'Usage: sbatch oscar/train.sbatch [pilot|train] [extra Dreamer flags]' >&2; exit 1 ;;
esac
if [[ $# -gt 0 ]]; then shift; fi
seed=${REAI_SEED:-0}
run_dir=${REAI_RUN_DIR:-$HOME/scratch/reai/crafter-${mode}-seed${seed}}
mkdir -p "$run_dir"
# Prevent two jobs from writing to the same replay/checkpoint directory.
exec 9>"$run_dir/.training.lock"
flock -n 9 || { echo "Another job is using $run_dir" >&2; exit 1; }
cd "$repo"
metadata="$run_dir/job-${SLURM_JOB_ID}"
mkdir -p "$metadata"
git rev-parse HEAD > "$metadata/git-revision.txt"
git diff --binary > "$metadata/working-tree.patch"
git status --short > "$metadata/git-status.txt"
python -m pip freeze > "$metadata/requirements-resolved.txt"
nvidia-smi > "$metadata/nvidia-smi.txt"
python oscar/preflight.py
python -u World_Model/finetune_dreamerv3_crafter.py \
  --configs crafter size12m \
  --logdir="$run_dir" --seed="$seed" \
  --jax.platform=cuda --jax.prealloc=False \
  --run.steps="$steps" --run.train_ratio="$ratio" \
  --run.save_every="$save_every" --run.log_every=30 \
  --run.report_every=300 --replay.size=100000 \
  --logger.outputs jsonl "$@"

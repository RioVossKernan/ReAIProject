#!/bin/bash
# Submit a command to run inside the team container on an Oscar compute node.
# Run on an Oscar login node from the repo checkout:
#
#   oscar/submit.sh [options] -- <command...>
#
# Options (defaults in brackets):
#   -n, --name NAME       run name, used in the job name and run dir   [job]
#   -p, --partition P     Slurm partition [$REAI_GPU_PARTITION if --gpus > 0, else batch]
#   -A, --account A       Slurm account                   [$REAI_ACCOUNT or Oscar default]
#   -g, --gpus N          GPUs                                          [1]
#       --gpu-type TYPE   GPU model, e.g. nvidia_rtx_a5000, l40s (list: sinfo -p <partition> -o %G) [any]
#   -c, --cpus N          CPU cores                                     [4]
#   -m, --mem SIZE        system RAM, e.g. 16G                          [16G]
#   -t, --time HH:MM:SS   walltime                                      [01:00:00]
#       --sif PATH        container image                     [$REAI_SIF]
#       --run-dir DIR     reuse an existing run dir instead of creating one
#       --sbatch-arg ARG  extra raw sbatch argument (repeatable)
#       --dry-run         print the sbatch command without submitting
#
# Each run gets $REAI_RUNS_ROOT/<name>_<timestamp>_<rand>/ containing the Slurm log,
# run_info.txt, and (GPU jobs) gpu_usage_<jobid>.csv. The command sees that
# directory as $REAI_RUN_DIR and runs with the repo mounted at /app.
#
# Examples:
#   oscar/submit.sh -n crafter-smoke -g 0 -c 1 -m 4G -t 00:10:00 -- python run_random.py
#   oscar/submit.sh -n gpu-check -p gpu-debug -g 1 -c 1 -m 4G -t 00:05:00 -- nvidia-smi
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

name=job partition="" account=$REAI_ACCOUNT gpus=1 gpu_type="" cpus=4 mem=16G time=01:00:00 run_dir="" dry_run=0
extra=()
while [[ $# -gt 0 ]]; do
  case $1 in
    -n|--name) name=$2; shift 2 ;;
    -p|--partition) partition=$2; shift 2 ;;
    -A|--account) account=$2; shift 2 ;;
    -g|--gpus) gpus=$2; shift 2 ;;
    --gpu-type) gpu_type=$2; shift 2 ;;
    -c|--cpus) cpus=$2; shift 2 ;;
    -m|--mem) mem=$2; shift 2 ;;
    -t|--time) time=$2; shift 2 ;;
    --sif) REAI_SIF=$2; shift 2 ;;
    --run-dir) run_dir=$2; shift 2 ;;
    --sbatch-arg) extra+=("$2"); shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
[[ $# -gt 0 ]] || { echo "missing command after -- (see --help)" >&2; exit 2; }
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "--name may only contain A-Z a-z 0-9 . _ -" >&2; exit 2; }

if [[ -z $partition ]]; then
  if (( gpus > 0 )); then partition=$REAI_GPU_PARTITION; else partition=batch; fi
fi
if [[ ! -e $REAI_SIF ]]; then
  echo "container not found: $REAI_SIF (see oscar/README.md, one-time setup step 4)" >&2
  exit 1
fi
REAI_SIF=$(realpath "$REAI_SIF")   # pin the exact image even if the symlink moves later

new_dir=0
if [[ -n $run_dir ]]; then
  [[ -d $run_dir ]] || { echo "--run-dir does not exist: $run_dir" >&2; exit 1; }
  run_dir=$(realpath "$run_dir")
elif (( dry_run )); then
  run_dir="$REAI_RUNS_ROOT/${name}_$(date +%Y%m%d-%H%M%S)_XXXX"
else
  # Random suffix so runs submitted in the same second never share a directory.
  mkdir -p "$REAI_RUNS_ROOT"
  run_dir=$(mktemp -d "$REAI_RUNS_ROOT/${name}_$(date +%Y%m%d-%H%M%S)_XXXX")
  chmod "$(printf '%o' $(( 0777 & ~$(umask) )))" "$run_dir"   # mktemp makes 700; follow umask instead
  new_dir=1
fi

args=(
  --job-name="reai-$name" --partition="$partition"
  --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem="$mem" --time="$time"
  --output="$run_dir/slurm-%j.out" --export=ALL
)
export REAI_REPO REAI_SIF REAI_BINDS REAI_ENV_FILE REAI_HF_HOME REAI_RUN_DIR="$run_dir" REAI_GPUS="$gpus"
(( gpus > 0 )) && args+=(--gres="gpu:${gpu_type:+$gpu_type:}$gpus")
[[ -n $account ]] && args+=(--account="$account")
args+=(${extra[@]+"${extra[@]}"})

if (( dry_run )); then
  printf 'sbatch'; printf ' %q' "${args[@]}" "$here/job.sbatch" "$@"; echo
  exit 0
fi

if ! sbatch "${args[@]}" "$here/job.sbatch" "$@"; then
  (( new_dir )) && rmdir "$run_dir"
  exit 1
fi
echo "run dir: $run_dir"

#!/bin/bash
# Submit a SCALAR job on OSCAR (run on a login node, from the repo checkout):
#
#   SCALAR/slurm/submit.sh <mode> [options] [-- config overrides...]
#
# Modes (GPUs):
#   run       (2) co-located: vLLM on GPU 0, SCALAR loop on GPU 1. Default way to run SCALAR.
#   api       (1) SCALAR loop with the Claude API (configs/anthropic.yaml; needs ANTHROPIC_API_KEY)
#   rl        (1) loop without an LLM; on an LLM cache miss it submits an `llm` job (staged mode).
#               Also the mode for oracle runs:  submit.sh rl -- run.library=oracle
#   llm       (1) vLLM + loop until the next training stage, then submits an `rl` job (staged mode)
#   bench     (1) training throughput benchmark
#   llmbench  (1) model-selection benchmark for $SCALAR_LLM_MODEL
#   eval      (1) evaluate a finished run (needs --run-dir)
#
# Options:
#   -n, --name NAME      run name, used in the run-dir and job name [the mode]          --run-dir DIR   resume / reuse an existing run dir
#   -c, --config FILE    SCALAR config (relative to SCALAR/) [configs/default.yaml]
#   -A, --account A      [$REAI_ACCOUNT]            -p, --partition P  [$REAI_GPU_PARTITION]
#   --gpu-type TYPE      e.g. nvidia_rtx_a5000 (list: sinfo -p gpu -o %G)
#   -t, --time HH:MM:SS  [run/rl 48:00:00, llm 04:00:00, others 01:00:00]
#   --cpus N [8]  --mem SIZE [64G]  --dry-run
#
# Overrides after `--` are saved in <run dir>/overrides.txt and reused by every
# follow-up job, so resubmissions (walltime, staged chain) continue the same run.
# Examples:
#   SCALAR/slurm/submit.sh bench -t 00:30:00
#   SCALAR/slurm/submit.sh run -n diamond-s0 -- run.seed=0
#   SCALAR/slurm/submit.sh rl -n oracle-diamond -- run.library=oracle
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/common.sh"
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

[[ $# -gt 0 ]] || { usage; exit 2; }
mode=$1; shift
case $mode in run) gpus=2; time=48:00:00 ;; api) gpus=1; time=48:00:00 ;; rl) gpus=1; time=48:00:00 ;; llm) gpus=1; time=04:00:00 ;;
  bench|llmbench|eval) gpus=1; time=01:00:00 ;; -h|--help) usage; exit 0 ;;
  *) echo "unknown mode $mode (see --help)" >&2; exit 2 ;; esac

name=$mode run_dir="" config="" account=$REAI_ACCOUNT partition=$REAI_GPU_PARTITION gpu_type="" cpus=8 mem=64G dry=0
while [[ $# -gt 0 ]]; do
  case $1 in
    -n|--name) name=$2; shift 2 ;;
    --run-dir) run_dir=$2; shift 2 ;;
    -c|--config) config=$2; shift 2 ;;
    -A|--account) account=$2; shift 2 ;;
    -p|--partition) partition=$2; shift 2 ;;
    --gpu-type) gpu_type=$2; shift 2 ;;
    -t|--time) time=$2; shift 2 ;;
    --cpus) cpus=$2; shift 2 ;;
    --mem) mem=$2; shift 2 ;;
    --dry-run) dry=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
# a resumed run reuses the Slurm options it was first submitted with (unless given again)
if [[ -n $run_dir && -f $run_dir/submit_opts.sh ]]; then
  # shellcheck disable=SC1091
  source "$run_dir/submit_opts.sh"
  account=${opt_account:-$account}; partition=${opt_partition:-$partition}; gpu_type=${opt_gpu_type:-$gpu_type}
fi
[[ $mode == api && -z $config && ! -f ${run_dir:-/nonexistent}/config_file.txt ]] && config=configs/anthropic.yaml
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "--name may only contain A-Z a-z 0-9 . _ -" >&2; exit 2; }
[[ $mode == eval && -z $run_dir ]] && { echo "eval needs --run-dir" >&2; exit 2; }

if [[ -z $run_dir ]]; then
  if (( dry )); then run_dir="$SCALAR_RUNS_ROOT/${name}_$(date +%Y%m%d-%H%M%S)_XXXX"
  else mkdir -p "$SCALAR_RUNS_ROOT"; run_dir=$(mktemp -d "$SCALAR_RUNS_ROOT/${name}_$(date +%Y%m%d-%H%M%S)_XXXX"); fi
fi
if (( ! dry )); then
  run_dir=$(realpath "$run_dir")
  if [[ ! -f $run_dir/overrides.txt ]]; then printf '%s\n' "$@" > "$run_dir/overrides.txt"
  elif [[ $# -gt 0 ]]; then echo "note: $run_dir already has overrides.txt; ignoring new overrides" >&2; fi
  [[ -n $config && ! -f $run_dir/config_file.txt ]] && echo "$config" > "$run_dir/config_file.txt"
  [[ -f $run_dir/submit_opts.sh ]] || printf 'opt_account=%q\nopt_partition=%q\nopt_gpu_type=%q\n' \
    "$account" "$partition" "$gpu_type" > "$run_dir/submit_opts.sh"
fi

args=(--job-name="scalar-$mode-$name" --partition="$partition" --nodes=1 --ntasks=1
      --cpus-per-task="$cpus" --mem="$mem" --time="$time" --gres="gpu:${gpu_type:+$gpu_type:}$gpus"
      --signal=B:USR1@600 --output="$run_dir/slurm-$mode-%j.out" --export=ALL)
[[ -n $account ]] && args+=(--account="$account")
export SCALAR_MODE=$mode SCALAR_RUN_DIR=$run_dir SCALAR_DIR
if (( dry )); then printf 'sbatch'; printf ' %q' "${args[@]}" "$here/job.sbatch"; echo; exit 0; fi
sbatch "${args[@]}" "$here/job.sbatch"
echo "run dir: $run_dir"

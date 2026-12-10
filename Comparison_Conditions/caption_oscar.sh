#!/usr/bin/env bash
# Shared launcher for the two LLaVA caption assignments.
set -eo pipefail
worker=$1
shift
stage=submit
case ${1:-} in
    --setup-job|--worker-job)
        stage=$1
        shift
        repo=${SLURM_SUBMIT_DIR:?Submit from the comparison checkout}
        ;;
    *)
        repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
        ;;
esac
cd "$repo"
scratch=${REAI_SCRATCH:-/oscar/scratch/$USER/reai}
runtime=${PILOT_RUNTIME:-$scratch/comparison-runtime}
native=${CAPTION_NATIVE_BUNDLE:-$scratch/pilots/reai-native576}
work=${CAPTION_WORK_ROOT:-$scratch/caption-300}/worker-$worker
model=llava-hf/llava-onevision-qwen2-7b-ov-hf
image_tag=v0.32.0-cu129
umask 077
mkdir -p "$work" "$runtime/tmp"
if [[ -z ${REAI_ENV_FILE:-} ]]; then
    REAI_ENV_FILE="$scratch/private/.reai.env"
    if [[ ! -r $REAI_ENV_FILE ]]; then
        REAI_ENV_FILE="$HOME/.reai.env"
    fi
fi
[[ -r $REAI_ENV_FILE ]] || { echo "Set REAI_ENV_FILE to your OSCAR credentials file." >&2; exit 1; }
[[ $REAI_ENV_FILE = /* ]] || REAI_ENV_FILE="$PWD/$REAI_ENV_FILE"
export REAI_ENV_FILE

export SCALAR_DIR="$repo/SCALAR"
if [[ ! -f $SCALAR_DIR/slurm/common.sh ]]; then
    export SCALAR_DIR="$native/SCALAR"
fi
[[ -f $SCALAR_DIR/slurm/common.sh ]] || {
    echo "The OSCAR helpers from main are missing. Use an updated checkout or set CAPTION_NATIVE_BUNDLE." >&2
    exit 1
}
source "$SCALAR_DIR/slurm/common.sh"
export SCALAR_HF_HOME="${CAPTION_HF_HOME:-$runtime/hf}"
export SCALAR_VLLM_SIF="${CAPTION_VLLM_SIF:-$runtime/images/vllm-openai-$image_tag.sif}"
export SCALAR_VLLM_SHIM="$runtime/vllm-shim"
export APPTAINER_CACHEDIR="$runtime/apptainer-cache" APPTAINER_TMPDIR="$runtime/tmp"
export TMPDIR="$runtime/tmp" XDG_CACHE_HOME="$runtime/cache"
export PIP_CACHE_DIR="$runtime/cache/pip"
export UV_CACHE_DIR="$runtime/cache/uv" UV_PYTHON_INSTALL_DIR="$runtime/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# The legacy comparison environment is sufficient. A fresh account only needs
# the caption client, so install a smaller environment without SCALAR or JAX.
client_env="$runtime/caption-venv"
if [[ -x $runtime/scalar-venv/bin/python ]]; then
    client_env="$runtime/scalar-venv"
fi
python="$client_env/bin/python"
export PYTHONPATH="$repo:$work/deps:$native${PYTHONPATH:+:$PYTHONPATH}"

run=("$python" -m Comparison_Conditions.caption_300 "$worker"
    --plan "$repo/Comparison_Conditions/caption_300_plan.json"
    --env "$REAI_ENV_FILE" --out "$work/summaries")
job="$repo/Comparison_Conditions/caption_oscar.sh"
account=()
[[ -z ${REAI_ACCOUNT:-} ]] || account=(--account="$REAI_ACCOUNT")

missing_packages() {
    local entry module package
    for entry in 'psycopg:psycopg[binary]>=3.2,<4' boto3 numpy 'PIL:pillow' imageio 'imageio_ffmpeg:imageio-ffmpeg'; do
        module=${entry%%:*}
        package=${entry##*:}
        "$python" -c "import $module" >/dev/null 2>&1 || printf '%s\n' "$package"
    done
    if ! "$python" -c 'from psycopg.pq import version; version()' >/dev/null 2>&1; then
        printf '%s\n' 'psycopg-binary>=3.2,<4'
    fi
}

model_cached() {
    local hf_home=$1
    python3 - "$hf_home/hub/models--llava-hf--llava-onevision-qwen2-7b-ov-hf" <<'PY'
import json
from pathlib import Path
import sys

cache = Path(sys.argv[1])
try:
    snapshot = cache / "snapshots" / (cache / "refs/main").read_text().strip()
    indexed = json.loads((snapshot / "model.safetensors.index.json").read_text())
    required = set(indexed["weight_map"].values()) | {
        "config.json", "tokenizer.json", "preprocessor_config.json",
    }
    complete = all((snapshot / name).stat().st_size > 0 for name in required)
except (OSError, ValueError, KeyError):
    complete = False
sys.exit(not complete)
PY
}

# Reuse a team cache when it already has this exact model. A CPU setup writes
# to the comparison cache by default and never downloads a different model.
if [[ -z ${CAPTION_HF_HOME:-} ]] && ! model_cached "$SCALAR_HF_HOME" && model_cached "$scratch/hf"; then
    export SCALAR_HF_HOME="$scratch/hf"
fi
if [[ -z ${CAPTION_VLLM_SIF:-} && ! -s $SCALAR_VLLM_SIF ]]; then
    for candidate in "$scratch/images/vllm-openai-$image_tag.sif" "${REAI_IMAGE_DIR:-}/vllm-openai-$image_tag.sif"; do
        if [[ -s $candidate ]]; then
            export SCALAR_VLLM_SIF="$candidate"
            break
        fi
    done
fi

setup_needed() {
    [[ ! -x $python || -n $(missing_packages) || ! -s $SCALAR_VLLM_SIF ||
       ! -f $SCALAR_VLLM_SHIM/torchcodec/__init__.py ]] || ! model_cached "$SCALAR_HF_HOME"
}

setup() {
    # Prevent simultaneous setup jobs on the same OSCAR account from racing.
    exec 8>"$runtime/caption-setup.lock"
    flock 8
    mkdir -p "$runtime/cache" "$(dirname "$SCALAR_VLLM_SIF")" "$SCALAR_HF_HOME"
    if [[ ! -x $python ]]; then
        echo "Creating a caption-only Python 3.11 environment."
        local uv
        uv=$(command -v uv || true)
        if [[ -z $uv ]]; then
            python3 -m venv "$runtime/bootstrap"
            "$runtime/bootstrap/bin/python" -m pip install uv
            uv="$runtime/bootstrap/bin/uv"
        fi
        "$uv" venv --python 3.11 "$client_env"
    fi
    local packages=()
    mapfile -t packages < <(missing_packages)
    if (( ${#packages[@]} )); then
        printf 'Installing missing Python dependencies: %s\n' "${packages[*]}"
        "$python" -m venv "$work/installer"
        "$work/installer/bin/python" -m pip install --target "$work/deps" "${packages[@]}"
    fi
    if [[ ! -s $SCALAR_VLLM_SIF ]]; then
        echo "Downloading the vLLM $image_tag image."
        apptainer pull --force "$SCALAR_VLLM_SIF.partial" "docker://vllm/vllm-openai:$image_tag"
        mv "$SCALAR_VLLM_SIF.partial" "$SCALAR_VLLM_SIF"
    fi
    if [[ ! -f $SCALAR_VLLM_SHIM/torchcodec/__init__.py ]]; then
        mkdir -p "$SCALAR_VLLM_SHIM/torchcodec"
        printf 'raise ImportError("torchcodec is disabled in this CUDA 12.9 runtime")\n' \
            > "$SCALAR_VLLM_SHIM/torchcodec/__init__.py"
    fi
    if ! model_cached "$SCALAR_HF_HOME"; then
        echo "Downloading $model."
        apptainer exec --cleanenv --bind "$SCALAR_HF_HOME" --env HF_HOME="$SCALAR_HF_HOME" \
            "$SCALAR_VLLM_SIF" python3 -c \
            'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])' "$model"
        model_cached "$SCALAR_HF_HOME" || { echo "The LLaVA snapshot is incomplete." >&2; exit 1; }
    fi
    preflight
}

preflight() {
    "$python" -c 'from VLM_Model import write_rulebook; import imageio.v3'
    "${run[@]}" --check
}

case $stage in
    --setup-job)
        setup
        exit
        ;;
    --worker-job)
        exec 9>"$work/job.lock"
        flock -n 9 || { echo "Worker $worker already has a running job." >&2; exit 1; }
        cache="$SCALAR_HF_HOME/runtime-cache"
        mkdir -p "$cache"/{xdg,config,vllm,triton,torchinductor,cuda,flashinfer}
        export APPTAINERENV_XDG_CONFIG_HOME="$cache/config"
        export APPTAINERENV_XDG_CACHE_HOME="$cache/xdg" APPTAINERENV_VLLM_CACHE_ROOT="$cache/vllm"
        export APPTAINERENV_TRITON_CACHE_DIR="$cache/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$cache/torchinductor"
        export APPTAINERENV_CUDA_CACHE_PATH="$cache/cuda" APPTAINERENV_FLASHINFER_WORKSPACE_BASE="$cache/flashinfer"
        source "$SCALAR_DIR/slurm/serve_llm.sh"
        trap 'if [[ -n ${SCALAR_LLM_PID:-} ]]; then kill "$SCALAR_LLM_PID" 2>/dev/null || true; fi' EXIT
        SCALAR_LLM_MODEL=$model
        SCALAR_SERVED_NAME=$model
        SCALAR_LLM_PORT=18491
        SCALAR_LLM_EXTRA='--limit-mm-per-prompt {"image":4}'
        echo "Captioning with $model."
        scalar_serve_llm "$work/server-$SLURM_JOB_ID.log"
        export VLM_BASE_URL="http://127.0.0.1:$SCALAR_LLM_PORT/v1" VLM_MODEL="$model"
        "${run[@]}" "$@"
        exit
        ;;
esac

[[ $# == 0 || ( $# == 1 && $1 == --check ) || ( $# == 2 && $1 == --limit && $2 =~ ^[1-9][0-9]*$ ) ]] || {
    echo "Usage: $0 $worker [--check | --limit N]" >&2
    exit 2
}
dependency=()
if setup_needed; then
    if [[ ! -x $python ]]; then echo "Missing caption Python environment."; else
        packages=$(missing_packages)
        if [[ -n $packages ]]; then printf 'Missing Python packages: %s\n' "$(tr '\n' ' ' <<<"$packages")"; fi
    fi
    [[ -s $SCALAR_VLLM_SIF ]] || echo "Missing vLLM $image_tag image."
    [[ -f $SCALAR_VLLM_SHIM/torchcodec/__init__.py ]] || echo "Missing vLLM compatibility shim."
    model_cached "$SCALAR_HF_HOME" || echo "Missing or incomplete $model weights."
    if [[ ${1:-} == --check ]]; then
        echo "Run the launcher without --check to schedule setup and captioning."
        exit 0
    fi
    setup_id=$(sbatch --parsable --chdir="$repo" "${account[@]}" -p "${CAPTION_CPU_PARTITION:-batch}" \
        -c 4 --mem=24G -t "${CAPTION_SETUP_TIME:-03:00:00}" -J "caption-2-7B-setup-$worker" \
        -o "$work/setup-%j.out" "$job" "$worker" --setup-job)
    setup_id=${setup_id%%;*}
    echo "Setup job: $setup_id"
    dependency=(--dependency="afterok:$setup_id")
else
    echo "Using cached Python dependencies, image and $model weights."
    preflight
    [[ ${1:-} != --check ]] || exit 0
fi

sbatch --chdir="$repo" "${account[@]}" "${dependency[@]}" -p "${REAI_GPU_PARTITION:-gpu}" \
    --gres="gpu:${CAPTION_GPU_TYPE:-l40s}:1" -c 4 --mem=48G -t "${CAPTION_TIME:-12:00:00}" \
    -J "caption-2-7B-$worker" -o "$work/job-%j.out" "$job" "$worker" --worker-job "$@"

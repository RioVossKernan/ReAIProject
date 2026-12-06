#!/bin/bash
# One-time SCALAR setup on an OSCAR login node (after the team's oscar/README.md setup):
#   SCALAR/slurm/setup_oscar.sh [--model <hf-id> | --no-model] [--vllm-tag <tag>]
# 1. creates SCALAR's venv ($SCALAR_VENV) with JAX+CUDA 12 and SCALAR/requirements.txt
# 2. pulls vLLM's official container ($SCALAR_VLLM_TAG, CUDA 12.9 build) to $SCALAR_VLLM_SIF
# 3. downloads the model weights ($SCALAR_LLM_MODEL, default Qwen/Qwen3-14B-AWQ, ~10 GB) into $SCALAR_HF_HOME
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
model=$SCALAR_LLM_MODEL vllm_tag=$SCALAR_VLLM_TAG
while [[ $# -gt 0 ]]; do
  case $1 in
    --model) model=$2; shift 2 ;;
    --no-model) model=""; shift ;;
    --vllm-tag) vllm_tag=$2; shift 2 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$(dirname "$SCALAR_VENV")" "$REAI_IMAGE_DIR" "$SCALAR_HF_HOME" "$SCALAR_RUNS_ROOT" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# 1. venv. uv fetches a managed Python 3.11, so no OSCAR python module is needed.
if ! command -v uv >/dev/null; then
  python3 -m pip install --user --quiet uv
  export PATH="$HOME/.local/bin:$PATH"
fi
[[ -x $SCALAR_VENV/bin/python ]] || uv venv "$SCALAR_VENV" --python 3.11
VIRTUAL_ENV=$SCALAR_VENV uv pip install --python "$SCALAR_VENV/bin/python" -r "$SCALAR_DIR/requirements.txt" "jax[cuda12]==0.10.2"
"$SCALAR_VENV/bin/python" -c "import jax, craftax, flax; print('jax', jax.__version__, '- venv OK')"

# 2. vLLM container
[[ $vllm_tag == "$SCALAR_VLLM_TAG" ]] || SCALAR_VLLM_SIF="$REAI_IMAGE_DIR/vllm-openai-$vllm_tag.sif"
if [[ ! -e $SCALAR_VLLM_SIF ]]; then
  apptainer pull "$SCALAR_VLLM_SIF.partial" "docker://vllm/vllm-openai:$vllm_tag"
  mv "$SCALAR_VLLM_SIF.partial" "$SCALAR_VLLM_SIF"   # only a complete image gets the final name
fi
# The cu129 images ship a torchcodec (audio decoding) built for CUDA 13, which crashes
# `vllm serve` at import time even for text models (vllm issues #60406, #63121). A stub
# package that raises ImportError is put first on the server's Python path; vLLM then
# just disables audio input, which SCALAR doesn't use.
mkdir -p "$SCALAR_VLLM_SHIM/torchcodec"
printf 'raise ImportError("torchcodec disabled by SCALAR (CUDA-13 build in a CUDA-12.9 image)")\n' \
  > "$SCALAR_VLLM_SHIM/torchcodec/__init__.py"
apptainer exec --cleanenv --bind "$SCALAR_VLLM_SHIM" --env PYTHONPATH="$SCALAR_VLLM_SHIM" "$SCALAR_VLLM_SIF" \
  python3 -c "import vllm; print('vllm', vllm.__version__)" | tee "$REAI_IMAGE_DIR/vllm-version.txt"
# Import the server module (where the torchcodec crash happened). This works on a CPU node;
# `vllm serve --help` does not (it stops with "Failed to infer device type" without a GPU).
apptainer exec --cleanenv --bind "$SCALAR_VLLM_SHIM" --env PYTHONPATH="$SCALAR_VLLM_SHIM" "$SCALAR_VLLM_SIF" \
  python3 -c "
import importlib.util as u
assert 'vllm-shim' in (u.find_spec('torchcodec').origin or ''), 'torchcodec stub is not first on the path'
import vllm.entrypoints.openai.api_server
print('vllm server imports OK')" \
  || echo "WARNING: vllm server import check failed (see above); the GPU job's vllm log will show the real error"

# 3. model weights (skip with --no-model, or if SCALAR_LLM_MODEL is a local folder)
if [[ -n $model && ! -e $model ]]; then
  apptainer exec --env HF_HOME="$SCALAR_HF_HOME" --bind "$SCALAR_HF_HOME" "$SCALAR_VLLM_SIF" \
    python3 -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$model"
  [[ $model == "$SCALAR_LLM_MODEL" ]] || echo "Set SCALAR_LLM_MODEL=$model in ~/.reai_oscar.env to serve it."
fi
echo "SCALAR setup done."

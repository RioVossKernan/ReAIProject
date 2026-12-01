# Shared settings for SCALAR's OSCAR scripts. Sourced, not executed.
# Reuses the team's oscar/env.sh (paths, Slurm account/partition, ~/.reai_oscar.env)
# and adds SCALAR-specific paths. Override any SCALAR_* value in ~/.reai_oscar.env.
SCALAR_DIR=${SCALAR_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
source "$SCALAR_DIR/../oscar/env.sh"

SCALAR_VENV=${SCALAR_VENV:-$HOME/reai/scalar-venv}                 # SCALAR's Python env (JAX + CUDA)
SCALAR_RUNS_ROOT=${SCALAR_RUNS_ROOT:-$REAI_RUNS_ROOT/scalar}        # one dir per SCALAR run
SCALAR_VLLM_SIF=${SCALAR_VLLM_SIF:-$REAI_IMAGE_DIR/vllm-openai.sif} # vLLM server container
SCALAR_HF_HOME=${SCALAR_HF_HOME:-$REAI_SCRATCH/hf}                  # model weights (put on project storage to avoid scratch purge)
SCALAR_LLM_MODEL=${SCALAR_LLM_MODEL:-Qwen/Qwen3-14B-AWQ}            # HF id or local path (docs/llm_selection.md)
SCALAR_LLM_PORT=${SCALAR_LLM_PORT:-8000}
SCALAR_LLM_MAX_LEN=${SCALAR_LLM_MAX_LEN:-32768}                     # the model's native context
SCALAR_LLM_GPU_UTIL=${SCALAR_LLM_GPU_UTIL:-0.90}
SCALAR_LLM_EXTRA=${SCALAR_LLM_EXTRA:---enable-prefix-caching}       # extra `vllm serve` flags (AWQ is auto-detected)
SCALAR_SERVED_NAME=scalar-llm                                       # name the loop asks for (llm.model)

scalar_activate() {
  [[ -x $SCALAR_VENV/bin/python ]] || { echo "SCALAR venv missing: $SCALAR_VENV (run SCALAR/slurm/setup_oscar.sh)" >&2; return 1; }
  source "$SCALAR_VENV/bin/activate"
  export PYTHONPATH="$SCALAR_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
}

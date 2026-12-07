#!/bin/bash
# Start the vLLM OpenAI-compatible server in the background on the GPU(s) in
# CUDA_VISIBLE_DEVICES and wait until it answers. Sourced by job.sbatch:
#   scalar_serve_llm <log_file>     -> sets SCALAR_LLM_PID, returns when ready
scalar_serve_llm() {
  local log=$1
  [[ -n $SCALAR_LLM_MODEL ]] || { echo "SCALAR_LLM_MODEL is not set" >&2; return 1; }
  [[ -e $SCALAR_VLLM_SIF ]] || { echo "vLLM image missing: $SCALAR_VLLM_SIF (run setup_oscar.sh)" >&2; return 1; }
  local binds="$SCALAR_HF_HOME" envs="HF_HOME=$SCALAR_HF_HOME,HF_HUB_OFFLINE=1,CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}"
  [[ -e $SCALAR_LLM_MODEL ]] && binds="$binds,$SCALAR_LLM_MODEL"
  if [[ -d $SCALAR_VLLM_SHIM ]]; then binds="$binds,$SCALAR_VLLM_SHIM"; envs="$envs,PYTHONPATH=$SCALAR_VLLM_SHIM"; fi
  echo "vLLM image: $SCALAR_VLLM_SIF | host driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  # shellcheck disable=SC2086
  apptainer exec --nv --cleanenv --bind "$binds" --env "$envs" \
    "$SCALAR_VLLM_SIF" vllm serve "$SCALAR_LLM_MODEL" \
      --served-model-name "$SCALAR_SERVED_NAME" --host 127.0.0.1 --port "$SCALAR_LLM_PORT" \
      --max-model-len "$SCALAR_LLM_MAX_LEN" --gpu-memory-utilization "$SCALAR_LLM_GPU_UTIL" \
      $SCALAR_LLM_EXTRA > "$log" 2>&1 &
  SCALAR_LLM_PID=$!
  local deadline=$((SECONDS + ${SCALAR_LLM_START_TIMEOUT:-1800}))
  until curl -sf "http://127.0.0.1:$SCALAR_LLM_PORT/v1/models" >/dev/null; do
    if ! kill -0 "$SCALAR_LLM_PID" 2>/dev/null; then echo "vLLM exited during startup; see $log" >&2; tail -20 "$log" >&2; return 1; fi
    (( SECONDS > deadline )) && { echo "vLLM did not become ready in time; see $log" >&2; return 1; }
    sleep 10
  done
  echo "vLLM ready on port $SCALAR_LLM_PORT (pid $SCALAR_LLM_PID, model $SCALAR_LLM_MODEL)"
}

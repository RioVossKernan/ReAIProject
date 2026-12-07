#!/bin/bash
# Batch body for SCALAR jobs. Submit with SCALAR/slurm/submit.sh, not directly.
set -uo pipefail
: "${SCALAR_MODE:?submit with SCALAR/slurm/submit.sh}" "${SCALAR_RUN_DIR:?}" "${SCALAR_DIR:?}"
source "$SCALAR_DIR/slurm/common.sh"
source "$SCALAR_DIR/slurm/serve_llm.sh"
scalar_activate || exit 1
cd "$SCALAR_DIR"

mapfile -t OVR < <(grep -v '^$' "$SCALAR_RUN_DIR/overrides.txt" 2>/dev/null || true)
CFG=()
[[ -f $SCALAR_RUN_DIR/config_file.txt ]] && CFG=(--config "$(cat "$SCALAR_RUN_DIR/config_file.txt")")
LLM_ARGS=("llm.base_url=http://127.0.0.1:$SCALAR_LLM_PORT/v1" "llm.model=$SCALAR_SERVED_NAME"
          "llm.max_model_len=$SCALAR_LLM_MAX_LEN")
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"

echo "== SCALAR $SCALAR_MODE | job $SLURM_JOB_ID on $(hostname) | gpus ${CUDA_VISIBLE_DEVICES:-none} | $(date -Is)"
echo "== repo $(git -C "$SCALAR_DIR" rev-parse --short HEAD 2>/dev/null) | run dir $SCALAR_RUN_DIR | overrides: ${OVR[*]:-none}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null

child=""
trap 'echo "== USR1 (walltime near): asking SCALAR to checkpoint"; [[ -n $child ]] && kill -USR1 "$child"' USR1
run_py() {  # run in background so the USR1 trap can forward the signal
  "$@" & child=$!
  local status
  while true; do wait "$child"; status=$?; kill -0 "$child" 2>/dev/null || break; done
  child=""; return "$status"
}
cleanup() { [[ -n ${SCALAR_LLM_PID:-} ]] && kill "$SCALAR_LLM_PID" 2>/dev/null; true; }
trap cleanup EXIT

follow_up() {  # submit the next job of the same run (capped)
  local n; n=$(( $(cat "$SCALAR_RUN_DIR/resubmits" 2>/dev/null || echo 0) + 1 ))
  if (( n > ${SCALAR_MAX_RESUBMITS:-30} )); then echo "== resubmit cap reached; not submitting $1" >&2; return 1; fi
  echo "$n" > "$SCALAR_RUN_DIR/resubmits"
  "$SCALAR_DIR/slurm/submit.sh" "$1" --run-dir "$SCALAR_RUN_DIR" || { echo "== follow-up submit failed" >&2; return 1; }
  echo "== submitted follow-up '$1' job"
}

loop=(python -m scalar.loop "${CFG[@]}" "run.dir=$SCALAR_RUN_DIR" "${OVR[@]}")
case $SCALAR_MODE in
  run)
    (( ${#GPUS[@]} >= 2 )) || { echo "run mode needs 2 GPUs" >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES=${GPUS[0]}; scalar_serve_llm "$SCALAR_RUN_DIR/vllm-$SLURM_JOB_ID.log" || exit 1
    export CUDA_VISIBLE_DEVICES=${GPUS[1]}
    run_py "${loop[@]}" "${LLM_ARGS[@]}"; code=$?
    case $code in 0) follow_up eval ;; 4) follow_up run ;; esac ;;
  api)   # Claude API (configs/anthropic.yaml): no vLLM server, the GPU is for training
    [[ -n ${ANTHROPIC_API_KEY:-} ]] || { echo "api mode needs ANTHROPIC_API_KEY (export it in ~/.reai_oscar.env)" >&2; exit 1; }
    python -c "import anthropic" 2>/dev/null || { echo "api mode needs the anthropic package: ~/.local/bin/uv pip install --python $SCALAR_VENV/bin/python anthropic==2.16.0" >&2; exit 1; }
    run_py "${loop[@]}"; code=$?
    case $code in 0) follow_up eval ;; 4) follow_up api ;; esac ;;
  rl)
    run_py "${loop[@]}" run.stop_on_llm_cache_miss=true; code=$?
    case $code in 0) follow_up eval ;; 3) follow_up llm ;; 4) follow_up rl ;; esac ;;
  llm)
    export CUDA_VISIBLE_DEVICES=${GPUS[0]}; scalar_serve_llm "$SCALAR_RUN_DIR/vllm-$SLURM_JOB_ID.log" || exit 1
    export JAX_PLATFORMS=cpu   # the GPU belongs to vLLM; codegen validation runs fine on CPU
    run_py "${loop[@]}" "${LLM_ARGS[@]}" --stop-before train; code=$?
    case $code in 0) follow_up eval ;; 5) follow_up rl ;; 4) follow_up llm ;; esac ;;
  bench)
    run_py python -m scalar.tools.benchmark_throughput --out "$SCALAR_RUN_DIR/throughput.json" "${OVR[@]}"; code=$? ;;
  llmbench)
    export CUDA_VISIBLE_DEVICES=${GPUS[0]}; scalar_serve_llm "$SCALAR_RUN_DIR/vllm-$SLURM_JOB_ID.log" || exit 1
    export JAX_PLATFORMS=cpu
    run_py python -m scalar.tools.llm_benchmark "${CFG[@]}" --out "$SCALAR_RUN_DIR/llm_bench.json" "${OVR[@]}" "${LLM_ARGS[@]}"; code=$? ;;
  eval)
    run_py python -m scalar.eval --run "$SCALAR_RUN_DIR"; code=$? ;;
  *) echo "unknown mode $SCALAR_MODE" >&2; exit 2 ;;
esac
echo "== SCALAR $SCALAR_MODE finished with exit code $code at $(date -Is)"
[[ $code == 2 ]] && echo "== run is STUCK: see $SCALAR_RUN_DIR/logs/events.jsonl and state.json (stuck_reason)"
exit "$code"

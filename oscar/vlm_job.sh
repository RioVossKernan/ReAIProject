#!/bin/bash
# Serve the VLM with vLLM inside the job, wait until it is healthy, run a client
# command against it, then stop the server. Runs inside the VLM container; submit with:
#
#   oscar/submit.sh -n vlm-rulebook -g 1 --gpu-type l40s -c 8 -m 64G -t 02:00:00 \
#     --sif "$REAI_VLM_SIF" -- bash oscar/vlm_job.sh \
#     python3 VLM_Model/write_rulebook.py --clips VLM_Model/clips --name onevision
#
# Works in the `vlm` image and in the official vLLM image (docker://vllm/vllm-openai):
# it needs only python3 and vllm in the container.
# With no command, it runs write_rulebook.py on VLM_Model/clips with --name smoke.
# The client sees VLM_BASE_URL and VLM_MODEL. Settings (environment):
#   VLM_MODEL            [llava-hf/llava-onevision-qwen2-7b-ov-hf]
#   VLM_PORT             [8000]
#   VLM_MAX_MODEL_LEN    context length; lower it on 24 GB GPUs [32768]
#   VLM_MAX_IMAGES       images per request (>= --num_frames) [32]
#   VLM_GPU_MEM          vLLM --gpu-memory-utilization [0.90]
#   VLM_STARTUP_TIMEOUT  seconds to wait for the server [1200]
#   VLM_SERVE_ARGS       extra `vllm serve` arguments
# Writes vllm.log and pip-freeze.txt to $REAI_RUN_DIR (or ./vlm_run).
set -euo pipefail

export VLM_MODEL=${VLM_MODEL:-llava-hf/llava-onevision-qwen2-7b-ov-hf}
port=${VLM_PORT:-8000}
export VLM_BASE_URL="http://127.0.0.1:$port/v1"
out=${REAI_RUN_DIR:-$PWD/vlm_run}
mkdir -p "$out"

(( $# )) || set -- python3 VLM_Model/write_rulebook.py --clips VLM_Model/clips --name smoke --max_clips 2

python3 -m pip freeze > "$out/pip-freeze.txt" 2>/dev/null || true
python3 -c "import torch, vllm; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| vllm', vllm.__version__)"

if [[ -n ${HF_HOME:-} ]]; then export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}; fi  # weights come from oscar/vlm_download.sh

# shellcheck disable=SC2086  # VLM_SERVE_ARGS is split on purpose
vllm serve "$VLM_MODEL" --host 127.0.0.1 --port "$port" \
  --dtype bfloat16 \
  --max-model-len "${VLM_MAX_MODEL_LEN:-32768}" \
  --gpu-memory-utilization "${VLM_GPU_MEM:-0.90}" \
  --limit-mm-per-prompt "{\"image\": ${VLM_MAX_IMAGES:-32}}" \
  ${VLM_SERVE_ARGS:-} > "$out/vllm.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT

echo "waiting for vLLM ($VLM_MODEL) on port $port; log: $out/vllm.log"
deadline=$(( SECONDS + ${VLM_STARTUP_TIMEOUT:-1200} ))
healthy() { python3 -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" \
  "http://127.0.0.1:$port/health" 2>/dev/null; }
until healthy; do
  if ! kill -0 "$server" 2>/dev/null; then
    echo "vLLM exited during startup; last log lines:" >&2; tail -n 40 "$out/vllm.log" >&2; exit 1
  fi
  if (( SECONDS > deadline )); then
    echo "vLLM not healthy after ${VLM_STARTUP_TIMEOUT:-1200}s" >&2; tail -n 40 "$out/vllm.log" >&2; exit 1
  fi
  sleep 10
done
echo "vLLM ready after ${SECONDS}s"

"$@"

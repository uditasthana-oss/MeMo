#!/usr/bin/env bash
# Launch an OpenAI-compatible vLLM server on local/rented NVIDIA GPUs.
# Matches paper Sec. 5 (Qwen2.5-32B-Instruct with YaRN RoPE scaling to 131K).
#
# Examples:
#   MODEL=Qwen/Qwen2.5-32B-Instruct PORT=4325 TP=2 YARN=1 bash configs/vllm_serve.sh
#   MODEL=checkpoints/memory_14b_deepspeed/epoch-2 PORT=4324 TP=1 YARN=0 bash configs/vllm_serve.sh
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-32B-Instruct}"
SERVED_NAME="${SERVED_NAME:-$MODEL}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-4325}"
TP="${TP:-1}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
YARN="${YARN:-0}"

ARGS=(
  --host "$HOST"
  --port "$PORT"
  --model "$MODEL"
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size "$TP"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
)

if [[ "$YARN" == "1" ]]; then
  ARGS+=(
    --max-model-len 131072
    --rope-scaling '{"type":"yarn","factor":4.0,"original_max_position_embeddings":32768}'
  )
fi

exec python3 -m vllm.entrypoints.openai.api_server "${ARGS[@]}"

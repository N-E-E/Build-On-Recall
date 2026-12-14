#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/common_env.sh"

require_dir "${QWEN_MODEL_PATH:-}" "Qwen model"
if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm command not found. Activate a CUDA-compatible vLLM environment." >&2
  exit 2
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
vllm serve "${QWEN_MODEL_PATH}" \
  --host "${VLLM_HOST:-127.0.0.1}" \
  --port "${VLLM_PORT:-8000}" \
  --served-model-name "${VLLM_MODEL}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.70}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" \
  --enable-prefix-caching

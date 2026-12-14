#!/usr/bin/env bash
# Shared runtime configuration for every paper experiment entry point.

if [[ -z "${ROOT:-}" ]]; then
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

ENV_FILE="${ENV_FILE:-${ROOT}/.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

if [[ ! -v CONDA_ENV ]]; then
  CONDA_ENV="jitmemory"
fi
EMBEDDER="${EMBEDDER:-${BGE_M3_PATH:-}}"
TOKENIZER="${TOKENIZER:-${QWEN_MODEL_PATH:-}}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}"
VLLM_API_KEY="${VLLM_API_KEY:-vllm-api-key}"
VLLM_MODEL="${VLLM_MODEL:-qwen3-4b}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-${DEEPSEEK_BASE_URL:-}}"
JUDGE_API_KEY="${JUDGE_API_KEY:-${DEEPSEEK_API_KEY:-}}"
JUDGE_MODEL="${JUDGE_MODEL:-${DEEPSEEK_MODEL:-}}"
export EMBEDDER TOKENIZER VLLM_BASE_URL VLLM_API_KEY VLLM_MODEL
export JUDGE_BASE_URL JUDGE_API_KEY JUDGE_MODEL

run_python() {
  if [[ -z "${CONDA_ENV}" ]]; then
    python -u "$@"
  elif [[ "${CONDA_ENV}" == /* ]]; then
    if [[ ! -x "${CONDA_ENV}/bin/python" ]]; then
      echo "Python executable not found in prefix environment: ${CONDA_ENV}" >&2
      return 2
    fi
    "${CONDA_ENV}/bin/python" -u "$@"
  else
    if ! command -v conda >/dev/null 2>&1; then
      echo "conda is unavailable; activate an environment and set CONDA_ENV=''." >&2
      return 2
    fi
    conda run -n "${CONDA_ENV}" --no-capture-output python -u "$@"
  fi
}

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    echo "${label} not found: ${path}" >&2
    return 2
  fi
}

require_dir() {
  local path="$1"
  local label="$2"
  if [[ -z "${path}" || ! -d "${path}" ]]; then
    echo "${label} directory is missing: ${path:-<unset>}" >&2
    echo "Configure it in ${ENV_FILE} (see .env.example)." >&2
    return 2
  fi
}

require_judge() {
  if [[ -z "${JUDGE_BASE_URL:-}" || -z "${JUDGE_API_KEY:-}" || -z "${JUDGE_MODEL:-}" ]]; then
    echo "Judge configuration is incomplete in ${ENV_FILE}." >&2
    echo "Set JUDGE_BASE_URL, JUDGE_API_KEY, and JUDGE_MODEL." >&2
    return 2
  fi
}

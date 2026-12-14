#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/common_env.sh"
METHOD="${1:-both}"
if [[ "${METHOD}" != "sync" && "${METHOD}" != "async" && "${METHOD}" != "both" ]]; then
  echo "usage: run_factconsolidation_sh.sh sync|async|both" >&2
  exit 2
fi

DATA="${DATA:-${ROOT}/benchmark/MemoryAgentBench/data/Conflict_Resolution.parquet}"
INPUT_ROOT="${INPUT_ROOT:-${ROOT}/prepared_inputs/factconsolidation_sh}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/runs/factconsolidation_sh}"
LENGTH="64k"

LIMIT_QUERIES="${LIMIT_QUERIES:-0}"

require_file "${DATA}" "MemoryAgentBench Conflict_Resolution data"
require_dir "${TOKENIZER}" "Qwen tokenizer"
require_dir "${EMBEDDER}" "BGE-M3"
require_judge

methods=("${METHOD}")
if [[ "${METHOD}" == "both" ]]; then
  methods=(sync async)
fi

length="${LENGTH}"
  prepared="${INPUT_ROOT}/${length}"
  run_python \
    "${ROOT}/experiment/factconsolidation_sh/prepare.py" \
    --data "${DATA}" \
    --length "${length}" \
    --out-dir "${prepared}" \
    --tokenizer-path "${TOKENIZER}" \
    --region-max-tokens 256 \
    --trigger-top-k 10 \
    --embedder "${EMBEDDER}" \
    --embedding-device "${PREPARE_EMBEDDING_DEVICE:-cuda:0}" \
    --embedding-batch-size 8

  for selected in "${methods[@]}"; do
    run_python \
      "${ROOT}/experiment/factconsolidation_sh/run.py" \
      --method "${selected}" \
      --data "${DATA}" \
      --length "${length}" \
      --prepared-dir "${prepared}" \
      --out-dir "${OUT_ROOT}/${selected}/${length}" \
      --run-id "factconsolidation_sh_${selected}_paper" \
      --limit-queries "${LIMIT_QUERIES}" \
      --trigger-top-k 10 \
      --compiled-top-k 8 \
      --raw-top-k 4 \
      --compiler-max-tokens 3072 \
      --answer-max-tokens 24 \
      --embedder "${EMBEDDER}" \
      --embedding-device "${COMPILED_EMBEDDING_DEVICE:-cpu}" \
      --embedding-batch-size 32 \
      --base-url "${VLLM_BASE_URL}" \
      --model "${VLLM_MODEL}" \
      --judge \
      --judge-base-url "${JUDGE_BASE_URL}" \
      --judge-model "${JUDGE_MODEL}" \
      --metrics \
      --resume
  done

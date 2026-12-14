#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/common_env.sh"
METHOD="${1:-both}"
if [[ "${METHOD}" != "sync" && "${METHOD}" != "async" && "${METHOD}" != "both" ]]; then
  echo "usage: run_detectiveqa.sh sync|async|both" >&2
  exit 2
fi

DATA="${DATA:-${ROOT}/benchmark/MemoryAgentBench/data/Long_Range_Understanding.parquet}"
INPUT_ROOT="${INPUT_ROOT:-${ROOT}/prepared_inputs/detectiveqa}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/runs/detectiveqa}"
CONTEXTS="${CONTEXTS:-0 1 2 3 4 5 6 7 8 9}"
AGGREGATE="${AGGREGATE:-1}"
LIMIT_QUERIES="${LIMIT_QUERIES:-0}"

require_file "${DATA}" "MemoryAgentBench Long_Range_Understanding data"
require_dir "${EMBEDDER}" "BGE-M3"
require_judge

methods=("${METHOD}")
if [[ "${METHOD}" == "both" ]]; then
  methods=(sync async)
fi

for context in ${CONTEXTS}; do
  padded="$(printf '%02d' "${context}")"
  prepared="${INPUT_ROOT}/context_${padded}"
  run_python \
    "${ROOT}/experiment/detectiveqa/prepare.py" \
    --data "${DATA}" \
    --context-index "${context}" \
    --out-dir "${prepared}" \
    --raw-target-tokens 180 \
    --raw-max-tokens 260 \
    --region-min-tokens 700 \
    --region-max-tokens 1000 \
    --boundary-quantile 0.2 \
    --trigger-top-k 8 \
    --embedder "${EMBEDDER}" \
    --embedding-device "${PREPARE_EMBEDDING_DEVICE:-cuda:0}" \
    --embedding-batch-size 8

  for selected in "${methods[@]}"; do
    run_python \
      "${ROOT}/experiment/detectiveqa/run.py" \
      --method "${selected}" \
      --data "${DATA}" \
      --context-index "${context}" \
      --prepared-dir "${prepared}" \
      --out-dir "${OUT_ROOT}/${selected}/context_${padded}" \
      --run-id "detectiveqa_${selected}_paper" \
      --limit-queries "${LIMIT_QUERIES}" \
      --trigger-top-k 8 \
      --compiled-top-k 4 \
      --raw-top-k 2 \
      --compiler-max-tokens 320 \
      --answer-max-tokens 512 \
      --embedder "${EMBEDDER}" \
      --embedding-device "${COMPILED_EMBEDDING_DEVICE:-cpu}" \
      --embedding-batch-size 16 \
      --base-url "${VLLM_BASE_URL}" \
      --model "${VLLM_MODEL}" \
      --judge \
      --judge-base-url "${JUDGE_BASE_URL}" \
      --judge-model "${JUDGE_MODEL}" \
      --metrics \
      --resume
  done
done

if [[ "${AGGREGATE}" == "1" && "${LIMIT_QUERIES}" == "0" ]]; then
  for selected in "${methods[@]}"; do
    run_python \
      "${ROOT}/experiment/detectiveqa/aggregate.py" \
      --run-root "${OUT_ROOT}/${selected}" \
      --expected-contexts 10
  done
fi

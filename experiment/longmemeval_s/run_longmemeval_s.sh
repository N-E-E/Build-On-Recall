#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/common_env.sh"
METHOD="${1:-both}"
if [[ "${METHOD}" != "sync" && "${METHOD}" != "async" && "${METHOD}" != "both" ]]; then
  echo "usage: run_longmemeval_s.sh sync|async|both" >&2
  exit 2
fi

DATA="${DATA:-${ROOT}/benchmark/MemoryAgentBench/data/Accurate_Retrieval.parquet}"
INPUT_ROOT="${INPUT_ROOT:-${ROOT}/prepared_inputs/longmemeval_s}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/runs/longmemeval_s}"
CONTEXTS="${CONTEXTS:-0 1 2 3 4}"
AGGREGATE="${AGGREGATE:-1}"

require_file "${DATA}" "MemoryAgentBench Accurate_Retrieval data"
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
    "${ROOT}/experiment/longmemeval_s/prepare.py" \
    --data "${DATA}" \
    --context-index "${context}" \
    --out-dir "${prepared}" \
    --embedder "${EMBEDDER}" \
    --embedding-device "${PREPARE_EMBEDDING_DEVICE:-cuda:0}" \
    --embedding-batch-size 4 \
    --raw-max-tokens 512 \
    --region-min-tokens 600 \
    --region-max-tokens 1000 \
    --boundary-quantile 0.2 \
    --trigger-top-k 8

  for selected in "${methods[@]}"; do
    run_python \
      "${ROOT}/experiment/longmemeval_s/run.py" \
      --method "${selected}" \
      --data "${DATA}" \
      --context-index "${context}" \
      --prepared-dir "${prepared}" \
      --out-dir "${OUT_ROOT}/${selected}/context_${padded}" \
      --run-id "longmemeval_s_${selected}_paper" \
      --trigger-top-k 8 \
      --compiled-top-k 4 \
      --raw-top-k 2 \
      --compiler-max-tokens 1024 \
      --answer-max-tokens 128 \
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

if [[ "${AGGREGATE}" == "1" ]]; then
  for selected in "${methods[@]}"; do
    run_python \
      "${ROOT}/experiment/longmemeval_s/aggregate.py" \
      --run-root "${OUT_ROOT}/${selected}" \
      --expected-contexts 5
  done
fi

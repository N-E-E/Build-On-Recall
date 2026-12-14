#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/common_env.sh"
METHOD="${1:?usage: run_locomo10.sh sync|async}"
if [[ "${METHOD}" != "sync" && "${METHOD}" != "async" ]]; then
  echo "unknown method: ${METHOD}" >&2
  exit 2
fi

DATA="${DATA:-${ROOT}/benchmark/locomo/data/locomo10.json}"
INPUT_ROOT="${INPUT_ROOT:-${ROOT}/prepared_inputs/locomo10}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/runs/locomo10/${METHOD}}"
SAMPLES="${SAMPLES:-0 1 2 3 4 5 6 7 8 9}"
RUN_ID="${RUN_ID:-locomo10_${METHOD}_paper}"
LIMIT_QA="${LIMIT_QA:-0}"
AGGREGATE="${AGGREGATE:-1}"

require_file "${DATA}" "LoCoMo data"
require_dir "${EMBEDDER}" "BGE-M3"
require_judge

for sample in ${SAMPLES}; do
  padded="$(printf '%02d' "${sample}")"
  run_python \
    "${ROOT}/experiment/locomo10/run.py" \
    --method "${METHOD}" \
    --data "${DATA}" \
    --sample-index "${sample}" \
    --trace "${INPUT_ROOT}/sample_${padded}/retrieval.jsonl" \
    --regions-manifest "${INPUT_ROOT}/sample_${padded}/regions.json" \
    --out-dir "${OUT_ROOT}/sample_${padded}" \
    --run-id "${RUN_ID}" \
    --limit-qa "${LIMIT_QA}" \
    --trigger-top-k 8 \
    --compiled-top-k 8 \
    --raw-top-k 4 \
    --compiler-max-tokens 2048 \
    --answer-max-tokens 128 \
    --embedder "${EMBEDDER}" \
    --embedding-device cpu \
    --embedding-batch-size 16 \
    --base-url "${VLLM_BASE_URL}" \
    --model "${VLLM_MODEL}" \
    --judge \
    --judge-base-url "${JUDGE_BASE_URL}" \
    --judge-model "${JUDGE_MODEL}" \
    --metrics \
    --resume
done

if [[ "${AGGREGATE}" == "1" && "${LIMIT_QA}" == "0" ]]; then
  run_python \
    "${ROOT}/experiment/locomo10/aggregate.py" \
    --run-root "${OUT_ROOT}" \
    --expected-samples 10
fi

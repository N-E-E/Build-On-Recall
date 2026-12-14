#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/common_env.sh"
METHOD="${1:-both}"
if [[ "${METHOD}" != "sync" && "${METHOD}" != "async" && "${METHOD}" != "both" ]]; then
  echo "usage: run_lifebench.sh sync|async|both" >&2
  exit 2
fi

DATA="${DATA:-${ROOT}/benchmark/1754955896-LifeBench/life_bench_data/locomo_format/our.json}"
INPUT_ROOT="${INPUT_ROOT:-${ROOT}/prepared_inputs/lifebench}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/runs/lifebench}"
SAMPLES="${SAMPLES:-0 1 2 3 4 5 6 7 8 9}"
JUDGE="${JUDGE:-1}"
LIMIT_QUERIES="${LIMIT_QUERIES:-0}"
AGGREGATE="${AGGREGATE:-1}"

require_file "${DATA}" "LifeBench data"
require_dir "${EMBEDDER}" "BGE-M3"
if [[ "${JUDGE}" == "1" ]]; then
  require_judge
fi

methods=("${METHOD}")
if [[ "${METHOD}" == "both" ]]; then
  methods=(sync async)
fi

for sample in ${SAMPLES}; do
  padded="$(printf '%02d' "${sample}")"
  prepared="${INPUT_ROOT}/sample_${padded}"
  tokenizer_path="${TOKENIZER:-frozen-input-does-not-require-tokenizer}"
  if [[ ! -f "${prepared}/raw_units.json" || ! -f "${prepared}/regions.json" ]]; then
    require_dir "${TOKENIZER}" "Qwen tokenizer"
  fi
  run_python \
    "${ROOT}/experiment/lifebench/prepare.py" \
    --data "${DATA}" \
    --sample-index "${sample}" \
    --out-dir "${prepared}" \
    --tokenizer-path "${tokenizer_path}" \
    --embedder "${EMBEDDER}" \
    --embedding-device "${PREPARE_EMBEDDING_DEVICE:-cuda:0}" \
    --embedding-batch-size 16 \
    --region-min-tokens 400 \
    --region-max-tokens 700 \
    --boundary-quantile 0.2 \
    --trigger-top-k 8

  for selected in "${methods[@]}"; do
    judge_args=()
    if [[ "${JUDGE}" == "1" ]]; then
      judge_args=(
        --judge
        --judge-base-url "${JUDGE_BASE_URL}"
        --judge-model "${JUDGE_MODEL}"
      )
    fi
    run_python \
      "${ROOT}/experiment/lifebench/run.py" \
      --method "${selected}" \
      --data "${DATA}" \
      --sample-index "${sample}" \
      --prepared-dir "${prepared}" \
      --out-dir "${OUT_ROOT}/${selected}/sample_${padded}" \
      --run-id "lifebench_${selected}_paper" \
      --limit-queries "${LIMIT_QUERIES}" \
      --trigger-top-k 8 \
      --compiled-top-k 8 \
      --raw-top-k 4 \
      --compiler-max-tokens 512 \
      --answer-max-tokens 256 \
      --embedder "${EMBEDDER}" \
      --embedding-device "${COMPILED_EMBEDDING_DEVICE:-cpu}" \
      --embedding-batch-size 16 \
      --base-url "${VLLM_BASE_URL}" \
      --model "${VLLM_MODEL}" \
      --metrics \
      --resume \
      "${judge_args[@]}"
  done
done

if [[ "${AGGREGATE}" == "1" && "${LIMIT_QUERIES}" == "0" ]]; then
  for selected in "${methods[@]}"; do
    run_python \
      "${ROOT}/experiment/lifebench/aggregate.py" \
      --run-root "${OUT_ROOT}/${selected}" \
      --expected-samples 10
  done
fi

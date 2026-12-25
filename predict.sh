#!/usr/bin/env bash
# Zalo AI Challenge 2026 — DataMate Official Offline Inference Entrypoint
# Reads read-only `/data` and writes `/result/submission.jsonl` + `/result/logs/<id>.json`.
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export VLLM_BATCH_INVARIANT=1
export VLLM_USE_FLASHINFER_SAMPLER=0

DATA_DIR="${DATA_DIR:-/data}"
RESULT_DIR="${RESULT_DIR:-/result}"

exec python3 -m datamate.cli predict \
  --data-dir "${DATA_DIR}" \
  --result-dir "${RESULT_DIR}" \
  "$@"

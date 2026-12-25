#!/usr/bin/env bash
# ZAC 2026 DataMate entry point: bash /code/predict.sh  (reads /data, writes /result/submission.jsonl + /result/logs/)
# All settings (model, seed=0, greedy, TP=2, 640 tokens) are fixed in /code/models/deployment.json.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false \
       PYTHONHASHSEED=0 VLLM_BATCH_INVARIANT=1 VLLM_USE_FLASHINFER_SAMPLER=0 NCCL_P2P_DISABLE=1 \
       DATAMATE_DEPLOYMENT_JSON=/code/models/deployment.json
mkdir -p /result
# Ordinary predictions require a fitted manifest. Only calibration runs may bypass it.
if (( $# )) && [[ $# != 1 || $1 != --collect-traces ]]; then
    echo "usage: predict.sh [--collect-traces]" >&2
    exit 2
fi
exec python3 -m datamate.cli predict --data-dir /data --result-dir /result "$@"

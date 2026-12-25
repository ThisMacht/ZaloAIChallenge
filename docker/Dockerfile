# syntax=docker/dockerfile:1
# ZAC 2026 DataMate submission image. Build context = build/submit (scripts/stage_submission.sh).
FROM python:3.13.11-slim-bookworm
ENTRYPOINT []
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false \
    VLLM_BATCH_INVARIANT=1 VLLM_USE_FLASHINFER_SAMPLER=0 NCCL_P2P_DISABLE=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DATAMATE_DEPLOYMENT_JSON=/code/models/deployment.json
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libnuma1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /code
COPY requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir -r /code/requirements.txt \
    && python -c "import torch;assert torch.version.cuda=='12.9',torch.version.cuda"
COPY models/ /code/models/
COPY training_code/ /code/training_code/
COPY pyproject.toml predict.sh README.md /code/
COPY src/ /code/src/
RUN pip install --no-cache-dir --no-deps -e /code \
    && python -c "from datamate.deployment import load_manifest,RUNTIME_PACKAGES;from importlib.metadata import version;\
assert all(version(k).split('+')[0]==v for k,v in RUNTIME_PACKAGES.items()),{k:version(k) for k in RUNTIME_PACKAGES};\
m=load_manifest('/code/models/deployment.json',calibrated=False,verify_assets=True);\
m['calibration'] is None or load_manifest('/code/models/deployment.json')" \
    && chmod +x /code/predict.sh
CMD ["bash", "/code/predict.sh"]

# syntax=docker/dockerfile:1
# Match the measured Python/CUDA-wheel runtime; reference hardware is 2x RTX5090.
FROM python:3.13.11-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_BATCH_INVARIANT=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    VLLM_NO_USAGE_STATS=1 \
    TOKENIZERS_PARALLELISM=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DATAMATE_DEPLOYMENT_JSON=/opt/models/deployment.json

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends build-essential libnuma1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/container-constraints.txt scripts/container-requirements.txt ./scripts/
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu130 \
        -r scripts/container-requirements.txt
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY predict.sh ./predict.sh

RUN pip install --no-cache-dir --no-deps -e . \
    && pip check \
    && python -c "import datamate.cli,torch;from datamate.deployment import RUNTIME_PACKAGES;from importlib.metadata import version;assert all(version(k).split('+')[0]==v for k,v in RUNTIME_PACKAGES.items());assert torch.version.cuda=='13.0'" \
    && chmod +x /workspace/predict.sh
ENTRYPOINT ["/workspace/predict.sh"]

FROM runtime AS submission
COPY docker_models/ /opt/models/
RUN python -c "from datamate.deployment import load_manifest;load_manifest('/opt/models/deployment.json',verify_assets=True)"

# syntax=docker/dockerfile:1

# Sewformer inference service image.
#
# Default build is CPU-only. For CUDA, build with:
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 -t sewformer:gpu .
# (or use docker-compose.gpu.yml — see docs/DOCKER.md)
#
# The checkpoint (~551 MB) is deliberately NOT baked into the image.
# Mount your local file read-only and point SEWFORMER_CHECKPOINT at it:
#   docker run -v /path/to/Detr2d-..._checkpoint_37.pth:/ckpts/checkpoint.pth:ro \
#              -e SEWFORMER_CHECKPOINT=/ckpts/checkpoint.pth \
#              -p 8000:8000 sewformer:local

ARG PYTHON_IMAGE=python:3.11-slim
FROM ${PYTHON_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.5.1
ARG TORCHVISION_VERSION=0.20.1

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # garment_pipeline is imported from the repo root (/app), while the
    # service runs from /app/Sewformer — PYTHONPATH makes
    # `python -m garment_pipeline ...` work from any working directory.
    PYTHONPATH=/app

# libgomp1: required by the torch wheel on slim base images.
# curl: convenience for in-container debugging and the HEALTHCHECK below.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

# Non-root runtime user.
RUN groupadd --system appuser \
 && useradd --system --gid appuser --create-home appuser

WORKDIR /app

# Dependencies first (better layer caching). PyTorch is installed separately
# because requirements.txt intentionally contains only the remaining packages
# (the correct torch build depends on the host's CPU/GPU setup).
COPY Sewformer/requirements.txt Sewformer/requirements-service.txt ./Sewformer/
RUN python -m pip install --upgrade pip \
 && python -m pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
        --index-url "${TORCH_INDEX_URL}" \
 && python -m pip install -r Sewformer/requirements.txt -r Sewformer/requirements-service.txt

# Application code: the Sewformer package plus the SewFactory `packages`
# it imports at runtime (customconfig, pattern). The Maya-based
# SewFactory/data_generator is not needed to serve inference.
COPY --chown=appuser:appuser Sewformer ./Sewformer
COPY --chown=appuser:appuser SewFactory/packages ./SewFactory/packages

# Unified garment pipeline (garment_pipeline/): canonical schema, parametric
# generator, synthetic dataset bridge, Sewformer adapter, NeuralTailor-style
# model, exporters, eval. It needs no extra dependencies beyond those above
# (numpy/scipy/matplotlib/torch). Its SewFactory template adapter also reads
# the pattern templates under SewFactory/meta_infos/Patterns, so copy those
# small JSON assets too. Run it with the Compose `pipeline` service, e.g.:
#   docker compose run --rm pipeline generate-pattern --category dress --random --out /app/outputs/dress.json
#   docker compose run --rm pipeline predict-image /app/outputs/photo.jpg --out /app/outputs/photo.pattern.json
COPY --chown=appuser:appuser garment_pipeline ./garment_pipeline
COPY --chown=appuser:appuser SewFactory/meta_infos ./SewFactory/meta_infos

RUN mkdir -p /app/Sewformer/outputs /ckpts \
 && chown -R appuser:appuser /app /ckpts

USER appuser
WORKDIR /app/Sewformer

EXPOSE 8000

# Loading the 551 MB checkpoint can take a minute on CPU, hence the long
# start period before health checks start counting failures.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health >/dev/null || exit 1

STOPSIGNAL SIGTERM

# Checkpoint comes from SEWFORMER_CHECKPOINT (see header). The device
# auto-detects (cuda if available, else cpu) unless SEWFORMER_DEVICE is set.
# Override the arguments to run CLI inference instead, e.g.:
#   docker run --rm sewformer:local python inference.py -t deepfashion -d assets/data/deepfashion
CMD ["python", "service.py", "--host", "0.0.0.0", "--port", "8000"]

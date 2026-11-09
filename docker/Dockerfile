# Pipeline + API image (CPU). For GPU training see scripts/gpu/README.md.
FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU torch wheel keeps the image small; swap the index for CUDA builds
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 \
 && pip install -r requirements.txt
COPY pyproject.toml config.yaml README.md ./
COPY src ./src
COPY deploy ./deploy
COPY data/gold ./data/gold
COPY data/aliases ./data/aliases
RUN pip install --no-deps -e .
EXPOSE 8000
# default: run the pipeline once (skipped if its DuckDB already exists in the mounted data volume), then serve the API
CMD ["sh", "-c", "DS=${ONCO__PROJECT__DATASET:-synthetic}; [ -f data/$DS/oncopatent.duckdb ] || python -m oncopatent run all; exec uvicorn oncopatent.api.app:app --host 0.0.0.0 --port 8000"]

# ---------------------------------------------------------------------------------------------------------------
# Scheduled LLM-extraction worker (homelab): pipeline + Claude Code CLI, runs as the host user so files written to
# the mounted data volume stay owned by that user. Auth: CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`).
# See deploy/homelab/README.md.
FROM base AS worker
ARG CLAUDE_CODE_VERSION=2.1.319
ARG UID=1000
ARG GID=1000
RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm util-linux && rm -rf /var/lib/apt/lists/* \
 && npm install -g @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION} && npm cache clean --force \
 && groupadd -g ${GID} onco && useradd -m -u ${UID} -g ${GID} onco && chown -R onco:onco /app
USER onco
ENV HOME=/home/onco DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
CMD ["sh", "deploy/homelab/run_extract_chunk.sh"]

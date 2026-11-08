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
COPY data/gold ./data/gold
COPY data/aliases ./data/aliases
RUN pip install --no-deps -e .
EXPOSE 8000
# default: run the pipeline once (skipped if its DuckDB already exists in the mounted data volume), then serve the API
CMD ["sh", "-c", "DS=${ONCO__PROJECT__DATASET:-synthetic}; [ -f data/$DS/oncopatent.duckdb ] || python -m oncopatent run all; exec uvicorn oncopatent.api.app:app --host 0.0.0.0 --port 8000"]

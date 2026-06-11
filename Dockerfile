# Dockerfile
# ============================================================================
# Stage 1 — builder: compile wheels, download models, freeze caches
# ============================================================================
FROM python:3.10-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy ONLY requirements first — leverage Docker layer cache
COPY requirements.txt .
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip==24.1 \
 && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# Pre-install the matching spaCy small model directly.
# `spacy download` relies on a live compatibility lookup that can drift over time.
RUN /opt/venv/bin/pip install --no-cache-dir \
    https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# ============================================================================
# Stage 2 — runtime: slim, non-root, only what we need at run time
# ============================================================================
FROM python:3.10-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers

# Minimal runtime libs (libgomp for torch, curl for healthchecks, git for dataset download)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --shell /bin/bash --create-home app

# Copy the venv from builder
COPY --from=builder /opt/venv /opt/venv
RUN pip install --no-cache-dir click==8.1.7 pytest==8.2.2

WORKDIR /app

# Copy source (kept last for cache efficiency)
COPY --chown=app:app pyproject.toml requirements.txt ./
COPY --chown=app:app src/ ./src/
COPY --chown=app:app config/ ./config/
COPY --chown=app:app scripts/ ./scripts/
COPY --chown=app:app tests/ ./tests/

# Install our package in editable mode (registers `gre` CLI)
RUN pip install --no-deps -e .

# Make project dirs and grant ownership
RUN mkdir -p /app/data/raw /app/data/interim /app/data/processed \
             /app/data/benchmarks /app/data/indexes \
             /app/artifacts/manifests /app/artifacts/kg_stats \
             /app/artifacts/tuning /app/artifacts/results /app/artifacts/figures \
             /app/logs /app/.cache/huggingface /app/.cache/sentence-transformers \
    && chown -R app:app /app

USER app

# Healthcheck — verify CLI is importable
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD python -c "import graphrag_eval; print('ok')" || exit 1

ENTRYPOINT ["gre"]
CMD ["--help"]

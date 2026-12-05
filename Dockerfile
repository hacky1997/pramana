# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first (cached layer); CPU-only torch on Linux via pyproject's index.
COPY pyproject.toml uv.lock README.md ./
# The langfuse extra is in the image; tracing stays off until LANGFUSE_* is set.
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra langfuse --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra langfuse
# Bake the embedding model into the image: no download at start-up.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV HF_HOME=/app/.hf
RUN .venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}', device='cpu')"

FROM python:3.11-slim AS runtime
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app:app /data
WORKDIR /app
COPY --from=build --chown=app:app /app /app
COPY --chown=app:app data/corpus /app/corpus
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HOME=/app/.hf HF_HUB_OFFLINE=1 \
    HOST=0.0.0.0 PORT=8080 EMBEDDING_MODEL=${EMBEDDING_MODEL} AUTO_INGEST=true \
    VECTOR_DB_DIR=/data/vector_db MEMORY_DB_PATH=/data/memory.db CORPUS_DIR=/app/corpus DEVICE=cpu
USER app
VOLUME ["/data"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health').status==200 else 1)"
CMD ["legal-rag", "serve"]

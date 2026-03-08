# ─── Stage 1: Build dependencies ────────────────────────────────────────────
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài Poetry
RUN pip install --no-cache-dir poetry==1.8.4 \
    && poetry config virtualenvs.in-project true

# Copy dependency files trước để tận dụng Docker layer cache
COPY pyproject.toml poetry.lock* ./

# Install dependencies (không install package này vì package-mode=false)
RUN poetry install --no-interaction --no-ansi --without dev


# ─── Stage 2: Runtime ────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Runtime deps (libgomp cho torch, git cho transformers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy virtualenv từ builder
COPY --from=builder /app/.venv /app/.venv

# Copy source code
COPY src/ ./src/
COPY migrations/ ./migrations/
COPY alembic.ini ./

# Thêm venv vào PATH
ENV PATH="/app/.venv/bin:$PATH"

# HuggingFace cache — sẽ được mount qua Docker volume
ENV HF_HOME=/cache/huggingface
ENV TRANSFORMERS_CACHE=/cache/huggingface/transformers

# Default: CPU (override bằng EMBEDDING_DEVICE=cuda trong docker-compose)
ENV EMBEDDING_DEVICE=cpu

EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

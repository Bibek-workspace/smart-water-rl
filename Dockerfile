# ============================================================
# Dockerfile – Smart Water Management RL
# ============================================================
# Multi-stage build:
#   Stage 1 (base)  : install system dependencies + Python env
#   Stage 2 (train) : training image (includes all dev deps)
#   Stage 3 (api)   : lean production API image
# ============================================================

# ---- Base stage ----
FROM python:3.11-slim AS base

# Prevents Python from writing .pyc files and enables log flushing
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps required by some RL / scientific libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        git \
    && rm -rf /var/lib/apt/lists/*

# ---- Training stage ----
FROM base AS trainer

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Default command: run training
CMD ["python", "train.py", "--config", "configs/ppo_config.yaml"]


# ---- API production stage ----
FROM base AS api

# Only install runtime dependencies (no training libs needed)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    grep -v "torch\|tensorboard\|dvc" requirements.txt > api_requirements.txt && \
    pip install -r api_requirements.txt

COPY sim/         ./sim/
COPY api/         ./api/
COPY configs/     ./configs/
COPY pipelines/   ./pipelines/
COPY monitoring/  ./monitoring/
COPY models/      ./models/

# Create necessary runtime directories
RUN mkdir -p logs reports data

# Expose FastAPI port
EXPOSE 8000

# Non-root user for security
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

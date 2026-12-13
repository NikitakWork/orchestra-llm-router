# ORCHESTRA — production image.
# Build from the orchestra project root:
#   docker build -t orchestra:latest -f deploy/Dockerfile .
FROM python:3.12-slim

WORKDIR /app

# System deps (minimal). No CUDA — GPU telemetry via NVML is optional no-op.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Application code & Python dependencies (runtime with otel extra for tracing; --pre for beta instrumentation).
COPY pyproject.toml README.md ./
COPY orchestra/ ./orchestra/
COPY config/ ./config/
COPY docs/ ./docs/
RUN pip install --no-cache-dir --pre -e ".[otel]" \
    && pip install --no-cache-dir uv

# Data directory for SQLite (mounted as volume in compose).
RUN mkdir -p /data

ENV ORCHESTRA_REGISTRY_YAML=/app/config/models.yaml
ENV ORCHESTRA_SQLITE_PATH=/data/orchestra.db
ENV ORCHESTRA_HOST=0.0.0.0
ENV ORCHESTRA_PORT=8001

EXPOSE 8001

CMD ["python", "-m", "orchestra.main"]

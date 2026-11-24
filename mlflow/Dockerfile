# Build context: the repo root (docker-compose.mlops.yml and CI's default both build from it).

ARG MLFLOW_IMAGE=ghcr.io/mlflow/mlflow:v3.18.0

# ==========================================
# Stage 1: Builder
# ==========================================
# Built on the MLflow image itself so pip sees the Flask and MLflow already installed
# there and adds only what is missing, instead of pulling newer copies.
FROM ${MLFLOW_IMAGE} AS builder

COPY mlflow/requirements.txt /build/requirements.txt

RUN pip install \
    --no-cache-dir \
    --prefix=/install \
    -r /build/requirements.txt


# ==========================================
# Stage 2: Runtime
# ==========================================
FROM ${MLFLOW_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=builder /install /usr/local
COPY mlflow/entrypoint.sh /entrypoint.sh

RUN useradd --create-home --shell /usr/sbin/nologin mlflow

USER mlflow

EXPOSE 5000

ENTRYPOINT ["/bin/sh", "/entrypoint.sh"]

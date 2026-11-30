FROM ghcr.io/astral-sh/uv:0.8.15-python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --group training --no-install-project

COPY config/ ./config/
COPY models/ ./models/
COPY src/ ./src/
COPY infrastructure/airflow/training/ ./infrastructure/airflow/training/
RUN uv sync --frozen --no-dev --group training \
    && uv run --no-sync python -m ipykernel install --sys-prefix \
    && useradd --create-home --uid 10001 trainer \
    && mkdir -p /artifacts /app/secrets \
    && chown -R trainer:trainer /app /artifacts

ENV PATH="/app/.venv/bin:${PATH}" \
    VIRTUAL_ENV="/app/.venv" \
    PYTHONUNBUFFERED="1" \
    GUARDIAN_TRAINING_OUTPUT_ROOT="/artifacts"

USER 10001:0
WORKDIR /app

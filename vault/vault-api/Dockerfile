FROM python:3.12-slim

# Run as a fixed non-root UID. Secret files mounted into /run/secrets must be
# readable by this UID (see README, "vault-api secrets").
RUN useradd --system --uid 10001 --no-create-home vaultapi

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
USER 10001

EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--access-logfile", "-", "app:create_app()"]

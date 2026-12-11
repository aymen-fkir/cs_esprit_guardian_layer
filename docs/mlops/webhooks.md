# MLflow webhooks

## Path

```text
MLflow model_version_tag.set (approval_status=approved)
  → HMAC-SHA256 signed POST
  → mlflow-webhook-receiver (uvicorn, :8090, in guardian-training:local image)
  → Airflow REST API
  → triton_export DAG
```

## Components

| Service | File / location | Role |
|---|---|---|
| `mlflow-webhook-receiver` | `compose/services/compose.mlops.yml` | `uvicorn guardian_layer.mlops.webhook.app:app --host 0.0.0.0 --port 8090` |
| `mlflow-webhook-init` | same file | registers the MLflow webhook |
| `airflow-users-init` | `compose/services/compose.airflow.yml` | creates the `webhook-receiver` Airflow user |

## Security

| Setting | Value |
|---|---|
| Signature | HMAC-SHA256 over the raw body, compared in constant time |
| Secret | `secrets/mlflow_webhook_secret.txt` |
| Payload encryption key | `secrets/mlflow_webhook_encryption_key.txt` |
| Replay window | 300 s (`mlflow_webhook` block in `config/settings.yaml`) |
| Airflow credential | `secrets/airflow_webhook_password.txt` |

The receiver only triggers the export DAG for versions whose `approval_status` became `approved`;
other tag changes are ignored.

## Tests

`tests/mlops/webhook/` verifies signature validation, replay rejection and DAG triggering.

## Related

[Comparison gate](comparison-gate.md) · [Triton export](../triton-export.md) ·
[Secrets and Vault](../getting-started/secrets-and-vault.md)

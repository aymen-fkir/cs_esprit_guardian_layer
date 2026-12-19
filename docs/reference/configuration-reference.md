# Configuration reference

This is the exhaustive index of where configuration lives. For the *why* behind each mechanism,
see [Configuration](../getting-started/configuration.md).

## `config/settings.yaml` blocks

| Block | Representative keys | Notes |
|---|---|---|
| `preprocess` | `min_samples`, `native_method`, `rolling_samples`, `max_span_seconds`, `spatial_chunk_rows`, `earth_radius_km` | `EXPECTED_KEYS` validator checks the exact feature column list |
| `static_check` | `down_after_seconds: 60.0`, `spoof_delta: 0.2`, `min_neighbors: 3`, `future_tolerance_seconds: 2.0` | class default for `down_after_seconds` is 10.0; YAML wins |
| `kalman` | `mode: filter`, `noise: fixed`, `process_ratio: 0.1`, `process_floor: 0.001`, `keep_repeats: true` | `CLEAN_REGISTRY` in `pipelines/denoise.py` |
| `inference` | `classes`, `default_threshold: 0.5`, `short_window_min_rate: 0.5` | classes `[sensor_malfunction, not_sensor_data]` |
| `long_window` | `grid_seconds: 300.0`, `window_seconds: [86400.0]`, `min_grid_points: 6` | must satisfy `min_grid_points >= preprocess.min_samples` |
| `elasticsearch` | endpoint, index | audit logging |
| `kafka` / `mcp` | bootstrap servers, MCP URL | fallback values |
| `mlflow` | tracking URI, registry, experiment names | `guardian-training-short`, `guardian-training-long` |
| `comparison_gate` | `max_f1_drop: 0.01`, `max_fpr_rise: 0.01`, `max_size_ratio: 1.2`, `candidate_max_age_hours: 48`, `rescore_attempts: 3` | first model: F1≥0.5, FPR≤0.1, ≤50 MB |
| `triton_export` | validation target, `atol: 1e-5`, `max_batch_size: 1024`, timeouts | tags `triton_export=validated|failed` |
| `triton_deploy` | buckets, aliases, `bucket_timeout_s: 60`, `bucket_retries: 3` | production and staging environments |
| `mlflow_webhook` | secret/encryption key paths, replay window 300 s | HMAC-SHA256 |
| `dataset_builder` | splits `0.70/0.15/0.15`, coverage minima, `short_model_dir` | note: `short_model_dir` is a legacy path; the build step labels with the production model from MLflow (#194) |
| `training_orchestration` | retries 3, 60 s backoff, schedules `0 2 * * *` / `0 3 * * *` | `GUARDIAN_TRAINING_*` overrides |

## Environment variables (most used)

| Variable | Used by | Meaning |
|---|---|---|
| `ENVIRONMENT` | all | `prod` enables strict JWE/Vault checks |
| `KAFKA_BOOTSTRAP_SERVERS` / `KAFKA_BOOTSTRAP` | Flink, prod stack | broker addresses; required in prod |
| `KAFKA_INPUT_TOPIC`, `KAFKA_VALIDATED_TOPIC`, `KAFKA_VERIFICATION_TOPIC`, `KAFKA_ANOMALY_TOPIC`, `KAFKA_CONFIRMATION_TOPIC`, `KAFKA_DLQ_TOPIC` | Flink jobs | topic overrides |
| `PARALLELISM` | Flink submitters | default 4 (inference 3) |
| `STATIC_CHECK_WINDOW_SECONDS` / `STATIC_CHECK_SLIDE_SECONDS` | static-check | default 20 / 5 |
| `TRITON_GRPC_URL`, `TRITON_MODEL_NAME` | inference job | `triton:8001`, `short_window` |
| `GUARDIAN_DATABASE_URL` | Flink sinks | Postgres/Supabase DSN |
| `GUARDIAN_CONFIG` | `Settings` | alternate settings YAML |
| `GUARDIAN_DATASETS_CONFIG` | dataset config | alternate datasets YAML |
| `GUARDIAN_OPENSEARCH_CONFIG` | OpenSearch setup | alternate OpenSearch YAML |
| `KEY_SOURCE` | signature verification | `vault`, `mcp`, `vault_then_mcp` |
| `JWE_DECRYPT`, `JWE_ENCRYPT_OUTPUT`, `JWE_ENCRYPT_CONFIRMATION`, `JWE_ENC` | JWE operators | prod feature flags |
| `VAULT_SECRETS_DIR`, `VAULT_ADDR`, `VAULT_NAMESPACE`, `VAULT_SKIP_VERIFY` | Vault Agent and jobs | key rendering and TLS |
| `MCP_URL`, `MCP_CA_CERT`, `MCP_CLIENT_CERT`, `MCP_CLIENT_KEY` | MCP client | endpoint and mTLS material |
| `ACTION_TAKER_*` | Action Taker | prefixed settings; `ACTION_TAKER_CONFIG`, `ACTION_TAKER_DRY_RUN` |
| `GUARDIAN_LAYER_LOG`, `GUARDIAN_LAYER_LOG_FORMAT` | logging | level and JSON format |
| `INFLUXDB_ORG`, `INFLUXDB_BUCKET` | monitoring / raw ingestor | defaults `guardian` / `telemetry` |
| `GF_SECURITY_ADMIN_PASSWORD` | Grafana | admin password |
| `POSTGRES_GRAFANA_HOST`, `POSTGRES_GRAFANA_PORT`, `POSTGRES_GRAFANA_USER`, `POSTGRES_GRAFANA_DB` | Grafana | Supabase session pooler datasource |
| `OPENSEARCH_HOST`, `OPENSEARCH_PORT`, `OPENSEARCH_USER`, `OPENSEARCH_GRAFANA_USER` | Fluent Bit / Grafana | Aiven OpenSearch |
| `KAFKA_BOOTSTRAP` (prod root file) | `docker-compose.prod.yml` | required external broker list |

## Secret files

See [Secrets and Vault](../getting-started/secrets-and-vault.md) for the complete list of files
under `secrets/` and `vault/secrets/`.

## Related

[Configuration](../getting-started/configuration.md) · [Tech stack](../overview/tech-stack.md) ·
[Compose topology](../deployment/compose-topology.md)

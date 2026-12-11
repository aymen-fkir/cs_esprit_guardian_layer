# OpenSearch logging

This page fixes the link from [`../ai/README.md`](../ai/README.md) and documents how Guardian
logs reach OpenSearch. The shipping configuration itself is in `infra/fluent-bit/`.

## Pipeline

```text
Guardian / Flink / MLflow / Airflow / Triton / Kafka containers
        → Docker JSON log driver
        → Fluent Bit (inputs → filters → Lua enrich/redact → outputs)
        → OpenSearch  (dev: Aiven + local Elasticsearch; prod: Aiven only)
        → Grafana
```

## Configuration files

| File | Purpose |
|---|---|
| `infra/fluent-bit/fluent-bit.conf` | dev main config |
| `infra/fluent-bit/fluent-bit.prod.conf` | prod main config — Aiven OpenSearch only |
| `infra/fluent-bit/inputs.conf` | tail container logs and Airflow task logs |
| `infra/fluent-bit/filters.conf`, `filters.prod.conf` | parsing/filtering |
| `infra/fluent-bit/parsers.conf` | parsers |
| `infra/fluent-bit/outputs.conf`, `outputs.prod.conf` | destinations; prod uses `Retry_Limit no_limits`, 1 G buffer, daily Logstash format |
| `infra/fluent-bit/enrich.lua` | index routing and metadata enrichment |
| `infra/fluent-bit/redact.lua` | secret masking |
| `infra/fluent-bit/slim.lua` | log trimming |
| `config/opensearch.yaml`, `config/opensearch.local.yaml` | Guardian's own OpenSearch client settings |

## Index groups

`enrich.lua` maps the Compose service name to a group and writes to `logs-<group>`:

| Group | Index prefix | Source |
|---|---|---|
| `guardian` | `logs-guardian-*` | Guardian services and Flink jobs |
| `mlflow` | `logs-mlflow-*` | MLflow tracking server |
| `airflow` | `logs-airflow-*` | scheduler + task logs with `dag_id`, `run_id`, `task_id`, `try_number` |
| `flink` | `logs-flink-*` | JobManager / TaskManager |
| `kafka` | `logs-kafka-*` | brokers |
| `triton` | `logs-triton-*` | inference servers |

The Python client (`guardian_layer/opensearch/main.py`, `client.py`, `documents.py`) applies an ISM
retention policy and an index template with keyword fields `service`, `container_name`,
`environment`, `level`. Configuration is YAML-only via `config/opensearch.yaml`
(`GUARDIAN_OPENSEARCH_CONFIG` override).

## Credentials

| File / variable | Use |
|---|---|
| `secrets/opensearch_fluentbit.conf` | one line `@SET OPENSEARCH_PASSWORD=<password>` |
| `secrets/opensearch_ca.pem` | Aiven project CA |
| `OPENSEARCH_HOST`, `OPENSEARCH_PORT`, `OPENSEARCH_USER` | Aiven endpoint |
| `OPENSEARCH_GRAFANA_USER` | Grafana reader (`grafana_reader` locally) |

Dev additionally ships a copy to local Elasticsearch `guardian-logs` (`ELASTIC_PASSWORD`,
`ELASTICSEARCH_PASSWORD`, `GUARDIAN_ELASTICSEARCH_URL`). Prod disables the local Elasticsearch
profile entirely.

## Log format from Python code

All AI/Guardian code logs via `guardian_layer.utils.logger.get_logger(__name__)` — never `print`,
never writing to OpenSearch itself. With `GUARDIAN_LAYER_LOG_FORMAT=json` each line is one JSON
object containing `@timestamp`, `level`, `logger`, `message`, caller `module` / `function` /
`line`, extra fields under `context`, and `exception` when present. Secrets are masked by
`redact.lua` before storage.

`GUARDIAN_LAYER_LOG` sets the level (`ERROR`, `WARNING`, `INFO`, `DEBUG`, `off`; default
`WARNING`). Local runs use a plain-text console format.

## Searching logs

In Grafana (`http://localhost:3000`) use the OpenSearch datasource and the `guardian-monitoring`
dashboard — 24 panels covering server logs, model verdicts and sensors. Useful queries:

```text
service:guardian AND level:ERROR
container_name:flink* AND context.sensor_id:<id>
service:airflow AND dag_id:train_short_models
```

## Related

[Observability](../architecture/observability.md) · [Dashboards](../deployment/dashboards.md) ·
[AI docs logging section](../ai/README.md#logging) ·
[Runbooks](../operations/runbooks.md)

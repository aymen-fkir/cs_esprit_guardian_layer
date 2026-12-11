# Observability

## Logging path

```text
container stdout → Fluent Bit (Lua enrich + redact) → OpenSearch logs-* → Grafana
```

- Code logs exclusively through `guardian_layer.utils.logger.get_logger(__name__)`; extra
  keyword arguments (e.g. `sensor_id=...`) become fields in `context`.
- `GUARDIAN_LAYER_LOG` sets the level; `GUARDIAN_LAYER_LOG_FORMAT=json` produces one JSON object
  per line with `@timestamp`, `level`, `logger`, `message`, `module`, `function`, `line`, `context`
  and `exception`. Compose sets the JSON format for Guardian and Flink services.
- `guardian_layer/opensearch/main.py::main()` installs a retention ISM policy and index template
  (`opensearch/documents.py`) with keyword fields `service`, `container_name`, `environment`,
  `level`, etc. Configuration is YAML-only via `config/opensearch.yaml`
  (`GUARDIAN_OPENSEARCH_CONFIG`).

## Fluent Bit

Defined in `compose/services/compose.monitoring.yml` and configured under `infra/fluent-bit/`:

| File | Purpose |
|---|---|
| `fluent-bit.conf`, `fluent-bit.prod.conf` | main config; prod ships only to Aiven OpenSearch |
| `inputs.conf` | tail container JSON logs and Airflow task logs |
| `filters.conf`, `filters.prod.conf` | parsing and filtering |
| `enrich.lua` | routes by compose service into index groups `kafka`, `flink`, `airflow`, `mlflow`, `triton`, `guardian` → `logs-<group>`; adds `dag_id`, `run_id`, `task_id`, `try_number` to Airflow logs |
| `redact.lua` | masks secret keys, Bearer/Basic headers, JWT-like tokens and URL credentials |
| `slim.lua`, `parsers.conf`, `outputs*.conf` | trimming, parsers, destinations |

Dev ships to Aiven OpenSearch **and** local Elasticsearch `guardian-logs`; prod ships only to
Aiven OpenSearch with `Retry_Limit no_limits` and a 1 G filesystem buffer.

## Index groups

| Prefix | Source |
|---|---|
| `logs-guardian-*` | Guardian services and Flink jobs |
| `logs-mlflow-*` | MLflow tracking server |
| `logs-airflow-*` | Airflow scheduler and task logs |
| `logs-flink-*`, `logs-kafka-*`, `logs-triton-*` | respective services |

Full setup, credentials and search examples are in
[`devops/opensearch-logging-quickref.md`](../devops/opensearch-logging-quickref.md).

## Grafana

`infra/grafana/dashboards/guardian-monitoring.json` has 24 panels in three sections:
1. Server logs, 2. Model verdicts, 3. Sensors. Datasources are provisioned by
`infra/grafana/provisioning/datasources.dev.yml` (local Postgres/Elasticsearch in dev;
Supabase Postgres + Aiven OpenSearch in prod). See [Dashboards](../deployment/dashboards.md).

## Metrics endpoints

| Service | URL |
|---|---|
| Grafana | `http://localhost:3000` |
| Flink JobManager | `http://localhost:8081` |
| Kafka UI | `http://localhost:8080` |
| InfluxDB | `http://localhost:8086` |

## Related

[Data flow](../overview/data-flow.md) · [OpenSearch logging](../devops/opensearch-logging-quickref.md) ·
[Test suite](../testing/test-suite.md)

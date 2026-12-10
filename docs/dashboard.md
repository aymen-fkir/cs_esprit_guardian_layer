# Guardian monitoring dashboard (Grafana)

Issue **#159**: one Grafana dashboard over **OpenSearch** (container / app logs) and **Supabase PostgreSQL** (predictions + sensor readings). Grafana only **reads** data; it does not ingest or generate it.

## Architecture

```
Compose services (stdout)
        │
        ▼  Docker json-file logs
   fluent-bit
        │
        ▼  indices logs-*
  OpenSearch  ──read──►  grafana (Server logs)
  Supabase    ──read──►  grafana (verdicts / sensors)
```

Kafka, Postgres, Grafana, and other non-Python services do **not** write to OpenSearch themselves. **Fluent Bit** is the log shipper: it collects container stdout and indexes documents shaped for the dashboard (`@timestamp`, `level`, `container_name`, `message`).

Flink (`jobmanager` / `taskmanager` / `job-submitter`) is **out of scope** here until `Dockerfile.flink` exists (owned separately). Skip those services for monitoring demos.

## What you need

| Piece | Role |
|---|---|
| `docker-compose.yml` → `grafana` | UI on `127.0.0.1:3000` |
| `docker-compose.yml` → `fluent-bit` | Ships Compose service stdout into OpenSearch |
| `infra/grafana/provisioning/datasources/datasources.yml` | OpenSearch + Postgres (Supabase) plugins |
| `infra/grafana/dashboards/guardian-monitoring.json` | Provisioned dashboard |
| `.env` | `GF_SECURITY_ADMIN_PASSWORD`, `OPENSEARCH_*`, `POSTGRES_GRAFANA_*` |
| `secrets/postgres_grafana_password.txt` | Supabase `reader` password for Grafana |
| `secrets/opensearch_grafana_password.txt` | OpenSearch Grafana reader password |
| `secrets/opensearch_ca.pem` | OpenSearch TLS CA (same as Fluent Bit) |
| `secrets/kafka_*.txt` | Non-empty **hex** passwords (CR/LF is stripped by the Kafka entrypoint) |

Start **`fluent-bit`** so logs reach OpenSearch. Fluent Bit does not ship its own logs (avoids a feedback loop).

## Start

Create secret files and fill `.env` (OpenSearch host/port, Grafana OpenSearch user, Supabase session pooler host, `reader.<project-ref>` user).

```bash
docker network create shared-backend 2>/dev/null || true

docker compose up -d grafana
```

Grafana no longer waits on local Elasticsearch or Compose Postgres. Those services can still run for Fluent Bit dual-ship / local apps.

Kafka + app services (after all `secrets/kafka_*_password.txt` are valid hex):

```bash
docker compose up -d --force-recreate kafka-1 kafka-2 kafka-3
# wait until brokers are Up (not Restarting)
docker compose up kafka-init   # must exit 0
docker compose up -d --build action-taker twin-mcp device-metadata-producer
```

Do **not** start Flink until `Dockerfile.flink` is available.

PostgreSQL panels read the ORM stage tables (`processed_readings`, `model_outputs`) in Supabase. Ensure those tables exist and contain rows before expecting non-empty sensor/verdict panels.

1. Open http://localhost:3000 (`admin` / value of `GF_SECURITY_ADMIN_PASSWORD`).
2. Open **Guardian monitoring** (or `/d/guardian-monitoring`).
3. The dashboard time picker defaults to **2004-02-01 → now** so Intel Lab sample rows and live Server logs appear together. Auto-refresh is **30s**.
4. **Connections → Data sources** → Test **OpenSearch** and **PostgreSQL**.

## Datasources

| Plugin | URL | Data |
|---|---|---|
| OpenSearch (`grafana-opensearch-datasource`) | `https://$OPENSEARCH_HOST:$OPENSEARCH_PORT` | Index pattern `logs-*` (`@timestamp`, `level`, `container_name`, `message`) via reader `grafana_reader` |
| PostgreSQL | Supabase session pooler | `processed_readings`, `model_outputs` (role `reader.<project-ref>`, `sslmode=require`) |

`container_name` is the Docker container name (e.g. `grafana`, `action-taker`, `guardian_layer-kafka-1-1`). `level` is inferred from the log line (`INFO` / `WARNING` / `ERROR` / `CRITICAL`).

## Dashboard sections

| Section | Panels |
|---|---|
| **1 · Server logs** | Total / Warnings / Errors / Critical · Logs by level (donut) · Top containers · Log explorer |
| **2 · Model verdicts** | Stored verdicts / Stored anomalies / Anomaly rate / Mean score · Verdict scores · Anomalies by sensor · Stored verdict details |
| **3 · Sensors** | Readings / Sensors / Clusters · Inventory · Avg value by cluster · Recent readings |

## Filters

| Variable | Use |
|---|---|
| **Time range** | Filters logs on `@timestamp`, sensors on `processed_readings.timestamp`, verdicts on `model_outputs.window_end` (default 2004-02-01 → now, refresh 30s) |
| **Log level** | OpenSearch panels only |
| **Sensor** / **Cluster** | Sensor + verdict panels |
| **Anomaly** | Verdict panels (`model_outputs.is_anomaly`) |

Sensor panels use `processed_readings`. Verdict panels use `model_outputs` (`score`, `is_anomaly`, `model_version`, `window_end`). Other Postgres tables are intentionally not queried.

## Expected empty states

- **Server logs** stay empty until Fluent Bit is running and at least one Compose service is emitting stdout into OpenSearch.
- Kafka brokers are noisy; quieter apps (e.g. `action-taker`) may show few lines until they handle traffic.
- **Model verdicts / Sensors** stay empty until rows exist in Supabase `model_outputs` / `processed_readings` (current sample data is dated 2004).
- Flink containers will not appear until Flink images/services are runnable.
- Narrowing the picker to “Last 15 minutes” hides 2004 Postgres rows; keep the wide default (or equivalent) to see both.

# Guardian monitoring dashboard (Grafana)

Issue **#108**: one Grafana dashboard over Elasticsearch (app logs) and PostgreSQL (predictions + sensor readings). Grafana only **reads** data; it does not ingest or generate it.

## What you need

| Piece | Role |
|---|---|
| `docker-compose.yml` → `grafana` | UI on `127.0.0.1:3000` |
| `grafana/provisioning/datasources/datasources.yml` | ES + Postgres plugins |
| `grafana/dashboards/guardian-monitoring.json` | Provisioned dashboard |
| `.env` | `GF_SECURITY_ADMIN_PASSWORD`, `ELASTIC_PASSWORD` |
| `secrets/postgres_password.txt` | Postgres password (Compose secret) |
| `secrets/postgres_grafana_password.txt` | Dedicated Grafana reader password |
| `secrets/elastic_grafana_password.txt` | Dedicated Elasticsearch reader password |

Optional (so **Server logs** panels leave zero): run library code with `GUARDIAN_ELASTICSEARCH_URL` and `ELASTICSEARCH_PASSWORD` set. There is no always-on log writer in this repo yet.

## Start

Create `secrets/postgres_password.txt`, `secrets/postgres_grafana_password.txt`, and `secrets/elastic_grafana_password.txt` with distinct, non-empty passwords.

```bash
docker compose up -d --wait postgres elasticsearch
```

On a fresh PostgreSQL volume, initialize the runtime tables as the database owner before starting Grafana. Set `POSTGRES_USER` and `POSTGRES_DB` in the shell if they differ from the defaults in `.env`, then run:

```bash
docker compose exec -T postgres psql \
  -U "${POSTGRES_USER:-guardian}" -d "${POSTGRES_DB:-guardian}" \
  < scripts/create-runtime-schema.sql
docker compose up -d grafana
```

The runtime `Postgress` storage writes JSONB records to `sensors`, `sensor_summaries`, and `verdicts`. The ORM stage tables created by `create_schema` are separate and are not used by this dashboard.

1. Open http://localhost:3000 (`admin` / value of `GF_SECURITY_ADMIN_PASSWORD`).
2. Open **Guardian monitoring** (or `/d/guardian-monitoring`).
3. **Connections → Data sources** → Test **Elasticsearch** and **PostgreSQL**.

## Datasources

| Plugin | URL (Compose network) | Data |
|---|---|---|
| Elasticsearch | `http://elasticsearch:9200` | Index `guardian-logs` (`@timestamp`, `level`, `logger`, `message`) through a dedicated reader |
| PostgreSQL | `postgres:5432` | `sensors`, `verdicts` (dedicated read-only role) |

## Dashboard sections

| Section | Panels |
|---|---|
| **1 · Server logs** | Total / Warnings / Errors / Critical · Log volume by level · Top loggers · Log explorer |
| **2 · Model verdicts** | Stored verdicts / Stored anomalies / Anomaly rate / Mean score · Verdict scores · Anomalies by sensor · Stored verdict details |
| **3 · Sensors** | Readings / Sensors / Clusters / Needs attention · Inventory · Attention detail · Avg value by cluster · Recent readings |

## Filters

| Variable | Use |
|---|---|
| **Time range** | Default **Last 30 days** for sensor readings and Elasticsearch logs |
| **Log level** | Elasticsearch panels only |
| **Sensor** / **Cluster** | Sensor + verdict panels |
| **Anomaly** | Verdict panels |

Sensor panels use the event timestamp stored in each sensor JSONB record. Verdict records have no timestamp or model-version field, so verdict panels cover all stored verdicts and are not constrained by the dashboard time range.

## Expected empty states

- **Server logs** stay empty until something writes to `guardian-logs` via `get_logger` + `GUARDIAN_ELASTICSEARCH_URL`. An empty index with a healthy ES datasource is normal.
- **Model verdicts / Sensors** stay empty until rows exist in Postgres. Telemetry mocks (`mocks/telemetry_generator.py`) are sensor data files, not ES logs.
- **Attention detail** shows quality-flagged readings and stored model anomalies when present.

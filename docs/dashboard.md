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
docker compose up -d grafana
```

PostgreSQL panels read the ORM stage tables (`processed_readings`, `model_outputs`) created by the storage schema (`create_schema`). Ensure those tables exist and contain rows before expecting non-empty sensor/verdict panels.

1. Open http://localhost:3000 (`admin` / value of `GF_SECURITY_ADMIN_PASSWORD`).
2. Open **Guardian monitoring** (or `/d/guardian-monitoring`).
3. **Connections → Data sources** → Test **Elasticsearch** and **PostgreSQL**.

## Datasources

| Plugin | URL (Compose network) | Data |
|---|---|---|
| Elasticsearch | `http://elasticsearch:9200` | Index `guardian-logs` (`@timestamp`, `level`, `logger`, `message`) through a dedicated reader |
| PostgreSQL | `postgres:5432` | `processed_readings`, `model_outputs` (dedicated read-only role) |

## Dashboard sections

| Section | Panels |
|---|---|
| **1 · Server logs** | Total / Warnings / Errors / Critical · Log volume by level · Top loggers · Log explorer |
| **2 · Model verdicts** | Stored verdicts / Stored anomalies / Anomaly rate / Mean score · Verdict scores · Anomalies by sensor · Stored verdict details |
| **3 · Sensors** | Readings / Sensors / Clusters / Needs attention · Inventory · Attention detail · Avg value by cluster · Recent readings |

## Filters

| Variable | Use |
|---|---|
| **Time range** | Filters sensor readings on `processed_readings.timestamp` (and log `@timestamp`). Default covers the 2004 Intel Lab sample window through now |
| **Log level** | Elasticsearch panels only |
| **Sensor** / **Cluster** | Sensor + verdict panels |
| **Anomaly** | Verdict panels (`model_outputs.is_anomaly`) |

Sensor panels use `processed_readings.timestamp`. Verdict panels read `model_outputs` (`score`, `is_anomaly`, `model_version`, `window_end`).

## Expected empty states

- **Server logs** stay empty until something writes to `guardian-logs` via `get_logger` + `GUARDIAN_ELASTICSEARCH_URL`. The index and its `@timestamp` mapping are created on the first write, so before then the Elasticsearch datasource test can report a missing index or date field; retry it after logs have been indexed.
- **Model verdicts / Sensors** stay empty until rows exist in `model_outputs` / `processed_readings`.
- **Attention detail** shows quality-flagged readings and stored model anomalies when present.

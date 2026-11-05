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

On a fresh PostgreSQL volume, initialize the application tables as the database owner before starting Grafana. Set `POSTGRES_USER` and `POSTGRES_DB` in the shell if they differ from the defaults in `.env`, then run:

```bash
uv run python - <<'PY'
import os
from pathlib import Path

from sqlalchemy import URL

from guardian_layer.storage import create_schema, make_engine

secret = Path("secrets/postgres_password.txt").read_text().rstrip("\r\n")
url = URL.create(
    "postgresql+psycopg",
    os.getenv("POSTGRES_USER", "guardian"),
    secret,
    "127.0.0.1",
    5432,
    os.getenv("POSTGRES_DB", "guardian"),
)
create_schema(make_engine(url.render_as_string(hide_password=False)))
PY
docker compose up -d grafana
```

`create_schema` only creates missing tables, so it is safe to rerun against an existing volume.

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
| **2 · Predictions** | Predictions / Anomalies / Anomaly rate / Mean score · Scores and anomalies · Anomalies by sensor · Prediction history |
| **3 · Sensors** | Readings / Sensors / Clusters / Needs attention · Inventory · Attention detail · Avg value by cluster · Recent readings |

## Filters

| Variable | Use |
|---|---|
| **Time range** | Default **Last 30 days** (covers older ingest timestamps) |
| **Time basis** | `ingest` → `processed_at` / `created_at`; `event` → `timestamp` / `window_end` |
| **Log level** | Elasticsearch panels only |
| **Sensor** / **Cluster** | Sensor + prediction panels |
| **Model version** / **Anomaly** | Prediction panels |

Prefer **Time basis = Ingest time**. Event times may be historical (e.g. dataset dates).

## Expected empty states

- **Server logs** stay empty until something writes to `guardian-logs` via `get_logger` + `GUARDIAN_ELASTICSEARCH_URL`. An empty index with a healthy ES datasource is normal.
- **Predictions / Sensors** stay empty until rows exist in Postgres. Telemetry mocks (`mocks/telemetry_generator.py`) are sensor data files, not ES logs.
- **Attention detail** shows quality-flagged readings when present; otherwise model anomalies.

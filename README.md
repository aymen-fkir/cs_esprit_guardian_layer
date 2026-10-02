# Guardian Layer

## AI/Data storage (Issue #8)

The four Guardian data stages share one PostgreSQL database. The ORM models are in
`guardian_layer.storage.models`:

| Table | Stage | Main fields |
| --- | --- | --- |
| `raw_readings` | Sensor input, including duplicates | `sensor_id`, `timestamp`, `value`, `unit`, `metadata` |
| `processed_readings` | Validated or cleaned readings | Same measurement fields, plus optional `quality_flags` |
| `transformed_windows` | Features from a sensor window | `sensor_id`, `window_start`, `window_end`, `features` |
| `model_outputs` | Anomaly decisions | `sensor_id`, `window_end`, `score`, `is_anomaly`, `model_version` |

Incoming timestamps are ISO 8601 strings **with a timezone offset**. Use
`guardian_layer.storage.database.parse_iso_timestamp` to convert them to UTC
`datetime` values before inserting them. PostgreSQL stores them as `TIMESTAMP
WITH TIME ZONE`. `metadata`, `quality_flags`, and `features` are JSONB columns;
the fields needed for per-sensor window queries have ordinary columns and indexes.

Start the database and initialize a fresh schema:

```powershell
docker compose up -d postgres
$env:GUARDIAN_DATABASE_URL = "postgresql+psycopg://guardian:guardian_dev@localhost:5432/guardian"
uv run guardian-db-init
```

Set `POSTGRES_PASSWORD` before starting Compose if you want a different local
password, and use that value in `GUARDIAN_DATABASE_URL`. Schema initialization
creates missing tables; it does not migrate existing tables after schema changes.

Use `insert_batch(engine, Model, rows)` to write many records in one transaction.
The ingestion pipeline can batch its writes instead of committing every reading.
Raw readings have no uniqueness constraint so duplicate arrivals remain available
for deduplication and audit. The processed and transformed stages can be written
independently, so they do not wait for a generated raw database ID.

```python
from guardian_layer.storage import RawReading, insert_batch, make_engine
from guardian_layer.storage.database import parse_iso_timestamp

engine = make_engine()
insert_batch(engine, RawReading, [{
    "sensor_id": "water-1",
    "timestamp": parse_iso_timestamp("2026-10-02T12:00:00Z"),
    "value": 1.5,
    "unit": "m",
    "sensor_metadata": {"lat": 36.78, "lon": 10.18, "type": "water_level"},
}])
```

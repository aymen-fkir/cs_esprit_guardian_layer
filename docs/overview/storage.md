# Storage

## Current relational model

Defined in `guardian_layer/storage/models.py` with `Base(DeclarativeBase)`. `record_id_type` is
`BigInteger` (integer on SQLite); JSON columns use `JSONB` on PostgreSQL.

| Table | Key columns | Constraints | Writer |
|---|---|---|---|
| `processed_readings` | `reading_id`, `sensor_id`, `cluster_id`, `timestamp`, `value`, `unit`, `metadata`, `quality_flags`, `processed_at` | unique `reading_id`; index `(sensor_id, timestamp)` | `sensor-validation-pipeline` → `SupabaseProcessedSink` |
| `transformed_windows` | `sensor_id`, `window_start`, `window_end`, `features` (JSONB), `transformed_at` | unique `(sensor_id, window_end)` | `model-inference-pipeline` → `SupabaseInferenceSink` |
| `model_outputs` | `transformed_window_id` (FK), `sensor_id`, `window_end`, `score`, `is_anomaly`, `model_name`, `model_version`, `mlflow_run_id` | unique `(transformed_window_id, model_name, model_version)` | `model-inference-pipeline` |
| `model_feature_sources` | `model_name`, `model_version`, `source_table`, `feature_keys` (JSON) | unique `(model_name, model_version, source_table)` | MLOps registration |
| `dataset_build_checkpoints` | `horizon`, `last_window_end`, `updated_at` | unique `horizon` | offline dataset builder (#140) |
| `dataset_build_artifacts` | `uri`, `content_hash`, `horizon`, `feature_schema`, `label_model`, `label_model_version`, `row_counts_split`, `row_counts_class`, `time_start`, `time_end` | — | offline dataset builder (#140) |

## Legacy document store

`guardian_layer/storage/connections/postgress.py` retains an asynchronous JSONB CRUD layer with a
`DatabaseConnection` singleton pool (`utils/connection.py`) and `TypeAdapter` serialisation:

| Domain model | Table | Shape |
|---|---|---|
| `Sensor` | `sensors` | `id` + `data` JSONB |
| `SensorSummary` | `sensor_summaries` | `id` + `data` JSONB |
| `Verdict` | `verdicts` | `id` + `data` JSONB |

Models are defined in `guardian_layer/models/processing.py`. This store is kept for backwards
compatibility; new writes go to the relational tables above.

## Sinks and idempotency

`guardian_layer/consumer_producer/kafka_consumer/shared/supabase_sink.py` provides
`SupabaseProcessedSink` and `SupabaseInferenceSink`:

- batched, idempotent writes using `ON CONFLICT DO NOTHING` on the unique keys above — necessary
  because Flink is at-least-once and replays messages after checkpoint recovery;
- least-privilege roles `transform_writer` and `inference_writer`;
- `normalize_database_url()` forces psycopg3;
- sink failures emit `E503_SUPABASE_SINK` to the DLQ.

`storage/database.py` has `make_engine()` (from `GUARDIAN_DATABASE_URL`), `create_schema()` /
`recreate_schema()` and a transactional `insert_batch()` that validates column names.

## Other stores

- **InfluxDB** — raw telemetry via the line-protocol writer in `raw_ingestor_job.py`; org
  `guardian`, bucket `telemetry`, measurement `sensor_reading`; dashboard at
  `infra/influxdb/dashboards/guardian-telemetry.yml`.
- **OpenSearch** — logs, not domain data. `guardian_layer/opensearch/` applies an ISM retention
  policy and index template; Fluent Bit does the shipping. See
  [`devops/opensearch-logging-quickref.md`](../devops/opensearch-logging-quickref.md).
- **Supabase Storage** — S3 buckets for datasets, MLflow artifacts and Triton models/snapshots.

## Migrations

Alembic lives entirely under `migrations/`: `alembic.ini`, `env.py`, `script.py.mako` and four
revisions:

| Revision | Purpose |
|---|---|
| `66aff83d5f38` | create guardian storage schema |
| `d8e9f0a1b2c3` | decouple processed readings from raw |
| `6f5b9f5ad44c` | grants and RLS |
| `c7d8e9f0a1b2` | dataset builder tables |

Grant and RLS SQL is mirrored under `migrations/sql/<revision>/`. Full procedure:
[`migration.md`](../migration.md) and
[`SupabaseDatabaseConfig.md`](../SupabaseDatabaseConfig.md).

## Related

[Data flow](data-flow.md) · [Dashboards](../deployment/dashboards.md) ·
[Configuration reference](../reference/configuration-reference.md)

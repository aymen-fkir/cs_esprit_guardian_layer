# Raw ingestor

**Job:** `guardian-processor-raw-ingestor` · **Entry:**
`src/guardian_layer/consumer_producer/kafka_consumer/raw_ingestor_job.py::main` ·
**Consumes:** `telemetry-validated` (group `raw-ingestor`) ·
**Writes:** InfluxDB bucket `telemetry`, measurement `sensor_reading`; `telemetry-dlq`.

This side path preserves the full validated telemetry stream for dashboards and later dataset
building. It does not participate in trust decisions.

## Pipeline

Defined in `jobs/raw_ingestor/pipeline/builder.py::build_pipeline()`:

| Stage | Implementation |
|---|---|
| Decrypt | `DecryptJwe` (prod, peer `guardian`) |
| Validate | `ValidateValidatedReading` — checks the canonical `Sensor` schema |
| Shard | `shard_for_line()` — stable sharding for batching |
| Batch | `InfluxBatcher` — groups line-protocol points |
| Write | `attach_async_influx_writer()` → `InfluxAsyncWriter` + `influx_http.py` line-protocol client |

Rejected readings and failed batches are written to `telemetry-dlq`.

## Destinations

| Setting | Default |
|---|---|
| InfluxDB URL | `http://localhost:8086` |
| Org | `guardian` (`INFLUXDB_ORG`) |
| Bucket | `telemetry` (`INFLUXDB_BUCKET`) |
| Measurement | `sensor_reading` |
| Credentials | `secrets/influxdb_username.txt`, `secrets/influxdb_password.txt`, `secrets/influxdb_token.txt` |

The dashboard definition is `infra/influxdb/dashboards/guardian-telemetry.yml`, provisioned by
`scripts/provision-influxdb-dashboard.sh`.

## Configuration

| Variable | Meaning |
|---|---|
| `INFLUXDB_URL`, `INFLUXDB_ORG`, `INFLUXDB_BUCKET` | destination |
| `INFLUXDB_TOKEN_FILE` / secret path | write token (must match the init token) |
| `KAFKA_VALIDATED_TOPIC`, `KAFKA_DLQ_TOPIC` | source and DLQ |
| `RAW_INGESTOR_PARALLELISM` | default 6 |

## Related

[Data flow](../../overview/data-flow.md) · [Storage](../../overview/storage.md) ·
[Dashboards](../../deployment/dashboards.md)

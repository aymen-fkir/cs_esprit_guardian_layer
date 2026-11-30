# Raw telemetry ingestion into InfluxDB

This guide explains the independent Flink job that copies raw Twin telemetry
from Kafka into InfluxDB. It is intended for teammates who need to run, support,
or extend the ingestion path.

## What this job does

`guardian-processor-raw-ingestor` reads `telemetry-ingest`, validates each
record as a raw `TwinSensorReading`, and writes valid readings to InfluxDB. It
runs alongside `sensor-validation-pipeline`; it does not consume that job's
output and does not apply the enrichment or sensor transformations used by the
validation pipeline.

```text
Twin
  |
  v
Kafka: telemetry-ingest
  |
  +--> sensor-validation-pipeline --> telemetry-validated
  |
  +--> guardian-processor-raw-ingestor --> InfluxDB
             |
             +--> rejected records --> telemetry-dlq
```

The job entrypoint is
[`raw_ingestor_job.py`](../../src/guardian_layer/consumer_producer/kafka_consumer/raw_ingestor_job.py).
The stream operators and sink are in
[`raw_ingestor.py`](../../src/guardian_layer/consumer_producer/kafka_consumer/jobs/raw_ingestor.py).
The schema is
[`TwinSensorReading`](../../src/guardian_layer/models/telemetry.py).

## Processing flow

1. **Consume from Kafka.** The source reads `telemetry-ingest` using the
   `guardian` SASL/PLAIN account and consumer group `raw-ingestor`. It resumes
   committed offsets; if this group has no committed offsets, it starts at the
   earliest available offset.
2. **Decrypt when configured.** Inbound JWE is decrypted only when
   `ENVIRONMENT=prod` and `JWE_DECRYPT=true`. The existing `DecryptJwe`
   operator reads keys from `/vault/secrets`, populated by the Vault Agent
   volume. JWE rejections are normalized to the raw ingestor's `E200_*` error
   family.
3. **Validate the raw schema.** The decoded JSON must be an object accepted by
   Pydantic's `TwinSensorReading` model. Malformed JSON or non-object payloads
   are rejected as `E100_DESERIALIZE`; model validation failures are rejected
   as `E300_SCHEMA`.
4. **Write valid readings.** Valid records are synchronously written to the
   configured InfluxDB bucket.
5. **Publish rejects.** Rejected records are sent to `telemetry-dlq` as JSON
   with `error_code`, `detail`, `raw`, and `failed_at` fields.

The raw path intentionally does not verify signatures, enrich metadata, or
convert readings into the guardian sensor model. Those remain responsibilities
of the existing validation pipeline.

## InfluxDB point format and replay behavior

Every valid reading becomes one point:

| Point component | Mapping |
| --- | --- |
| Measurement | `twin_sensor_reading` |
| Tags | `device_id`, `device_type`, `reading_id` |
| Fields | `value`, `unit`, `seq`; `status` and `location` when present |
| Timestamp | `ts`, written at microsecond precision |

Dictionary-valued `location` fields are serialized as compact JSON with sorted
keys, so the same reading produces the same field value every time.

InfluxDB identifies a point by measurement, tag set, and timestamp. Since the
reading ID is included in the tag set, retries and Flink checkpoint replays
write to the same point rather than creating duplicate points. The writer
retries transient HTTP failures (408, 425, 429, and 5xx) and transport errors
with exponential backoff. After the configured attempts are exhausted, the
exception is allowed to fail the Flink task; the record is not silently
dropped. Flink checkpointing is enabled every 30 seconds, and a restarted job
can replay records since its last completed checkpoint.

Retry settings can be overridden in the taskmanager environment:

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `INFLUXDB_MAX_ATTEMPTS` | `5` | Total write attempts, including the first |
| `INFLUXDB_INITIAL_BACKOFF_SECONDS` | `1` | Delay before the first retry |
| `INFLUXDB_MAX_BACKOFF_SECONDS` | `30` | Maximum delay between retries |

## Compose services and configuration

### InfluxDB

[`docker-compose.monitoring.yml`](../../docker-compose.monitoring.yml) defines
an InfluxDB 2.7 service on the external `shared-backend` network. It keeps its
database and configuration in named volumes, exposes its UI on
`http://localhost:8086`, and has a healthcheck.

The organization and bucket default to `guardian` and `telemetry`. Override
them in `.env` with `INFLUXDB_ORG` or `INFLUXDB_BUCKET` if needed. The same
values are passed to the Flink taskmanagers.

### Flink

[`docker-compose.processing.yml`](../../docker-compose.processing.yml) submits
the raw job as a separate Flink job. Both jobs use parallelism 6. The
taskmanagers have 6 slots each and 2 replicas, for 12 slots total.

The raw submitter sets:

- `KAFKA_USERNAME=guardian`
- `KAFKA_PASSWORD_FILE=/run/secrets/kafka_client_password`
- `KAFKA_GROUP_ID=raw-ingestor`

The Kafka ACL provisioning script grants `User:guardian` read access to that
consumer group. The raw job also uses the existing `guardian` Kafka topic
permissions to read `telemetry-ingest` and publish `telemetry-dlq`.

The taskmanagers receive the InfluxDB URL, organization, bucket, and token-file
path through environment variables. The token itself is mounted as a Docker
secret, not passed as plaintext environment data.

## Secrets required for local Compose

Create these files under the repository's ignored `secrets/` directory before
starting the services:

| File | Used by |
| --- | --- |
| `secrets/influxdb_username.txt` | InfluxDB initial setup |
| `secrets/influxdb_password.txt` | InfluxDB initial setup |
| `secrets/influxdb_token.txt` | InfluxDB initial setup and Flink writes |
| `secrets/kafka_client_password.txt` | Flink Kafka source and DLQ sink |

Use the same InfluxDB token for initial setup and the Flink sink. Do not commit
these files. The existing Kafka password secret must also be present as
described by the repository's local Kafka setup.

## Starting and checking the job

Ensure the `shared-backend` network exists and the Kafka broker and topic
provisioning services are running. Then start InfluxDB and the processing
stack:

```powershell
docker compose -f docker-compose.monitoring.yml up -d influxdb
docker compose -f docker-compose.processing.yml up -d
```

Useful checks:

```powershell
docker compose -f docker-compose.monitoring.yml ps influxdb
docker compose -f docker-compose.monitoring.yml logs influxdb
docker compose -f docker-compose.processing.yml logs raw-ingestor-submitter
docker compose -f docker-compose.processing.yml logs taskmanager
```

The Flink dashboard is available at `http://localhost:8081`. Confirm that
`guardian-processor-raw-ingestor` is running alongside
`sensor-validation-pipeline`. The InfluxDB UI is at `http://localhost:8086`;
use the configured organization and bucket to inspect the
`twin_sensor_reading` measurement.

If Kafka reports a group authorization error, check the `raw-ingestor` ACL in
`scripts/kafka-init.sh` and inspect the Kafka initialization logs. If writes
fail, check InfluxDB health, the taskmanager's token secret mount, and the
configured organization and bucket. Exhausted transient write retries fail the
Flink task visibly; inspect taskmanager logs and the Flink dashboard for
restarts or backpressure.

## Focused tests

The unit tests for validation, point mapping, and write retries are in
[`test_raw_ingestor.py`](../../tests/consumer_producer/test_raw_ingestor.py).
Run them with the existing JWE and enrichment regression tests:

```powershell
$env:PYTHONPATH = "src"
uv run pytest tests/consumer_producer/test_raw_ingestor.py tests/consumer_producer/test_vault_jwe.py tests/consumer_producer/test_kafka_consumer_enrichment.py
```

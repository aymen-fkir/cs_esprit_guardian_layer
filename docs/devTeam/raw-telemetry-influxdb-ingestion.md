# Validated telemetry ingestion into InfluxDB

This guide explains the Flink job that copies validated `Sensor` telemetry from
Kafka into InfluxDB for time-series observability. It is intended for teammates
who need to run, support, or extend the ingestion path.

## What this job does

`guardian-processor-raw-ingestor` reads `telemetry-validated`, validates each
record against the `Sensor` model, and writes valid readings to InfluxDB. It
runs alongside `sensor-validation-pipeline` and `static-check-pipeline` using its
own consumer group (`raw-ingestor`).

```text
Twin
  |
  v
Kafka: telemetry-ingest
  |
  v
sensor-validation-pipeline --> Kafka: telemetry-validated
                                   |
                                   +--> static-check-pipeline
                                   |
                                   +--> guardian-processor-raw-ingestor --> InfluxDB
                                              |
                                              +--> rejected records --> telemetry-dlq
```

The job entrypoint is
[`raw_ingestor_job.py`](../../src/guardian_layer/consumer_producer/kafka_consumer/raw_ingestor_job.py).
The stream operators and writer are in
[`jobs/raw_ingestor/`](../../src/guardian_layer/consumer_producer/kafka_consumer/jobs/raw_ingestor/).
The schema is
[`Sensor`](../../src/guardian_layer/models/sensor.py).

## Processing flow

1. **Consume from Kafka.** The source reads `telemetry-validated` using the
   `guardian` SASL/PLAIN account and consumer group `raw-ingestor`. It resumes
   committed offsets; if this group has no committed offsets, it starts at the
   earliest available offset. Because `telemetry-validated` already carries
   plain `Sensor` JSON emitted by `sensor-validation-pipeline`, JWE decryption is
   disabled on this consumer (`JWE_DECRYPT=false`).
2. **Validate & format once.** `ValidateValidatedReading` validates each JSON
   object against Pydantic's `Sensor` model and immediately emits its
   deterministic InfluxDB line-protocol string (avoiding a second JSON/Pydantic
   round trip). Malformed JSON or non-object payloads are rejected as
   `E100_DESERIALIZE`; model or validator failures are rejected as `E300_SCHEMA`.
3. **Checkpointed micro-batching.** `InfluxBatcher` (`KeyedProcessFunction`,
   keyed by deterministic shard `0..PARALLELISM-1`) buffers line-protocol strings
   in Flink checkpointed `ListState` and flushes whenever a shard reaches
   `INFLUXDB_BATCH_SIZE` (default `1000`) or `INFLUXDB_FLUSH_INTERVAL_MS`
   (default `1000` ms) elapses.
4. **Async I/O gzipped batch writes.** `InfluxAsyncWriter` (`AsyncFunction` via
   PyFlink `AsyncDataStream.unordered_wait` on PyFlink 2.2+ / dedicated `asyncio`
   event-loop adapter on PyFlink 1.20.x) writes gzip-compressed batches over a
   persistent `httpx.AsyncClient` keep-alive pool to `/api/v2/write`.
5. **Publish rejects & failed batches.** Rejected inputs and InfluxDB batches
   that fail after retries (or hit non-retryable 4xx / timeouts) are logged at
   `ERROR` with explicit `signal` (`INFLUXDB_UNREACHABLE`, `INFLUXDB_TIMEOUT`,
   `INFLUXDB_WRITE_ERROR`) and `reason`, and routed to `telemetry-dlq` with
   `E5xx` codes (so `action_taker` does not falsely quarantine sensors).

## InfluxDB point format and replay behavior

Every valid reading becomes one point:

| Point component | Mapping |
| --- | --- |
| Measurement | `sensor_reading` |
| Tags | `sensor_id`, `cluster_id`; `reading_id`, `sensor_type`, and `zone_id` when present |
| Fields | `value`, `unit`; `status`, `quality_flags`, `packet_order`, `lat`, `lon`, `lower_range`, and `upper_range` when present |
| Timestamp | `timestamp`, written at microsecond precision |

InfluxDB identifies a point by measurement, tag set, and timestamp. Including
`reading_id` in the tag set ensures retries and Flink checkpoint replays write
to the same point rather than creating duplicate points. The writer retries
transient HTTP failures (408, 425, 429, and 5xx) and transport errors with
exponential backoff. After the configured attempts are exhausted, the exception
is allowed to fail the Flink task; the record is not silently dropped. Flink
checkpointing is enabled every 30 seconds, and a restarted job can replay
records since its last completed checkpoint.

Batching, gzip, Async I/O, and retry settings can be overridden in the taskmanager environment:

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `INFLUXDB_BATCH_SIZE` | `1000` | Max line-protocol points per HTTP batch |
| `INFLUXDB_FLUSH_INTERVAL_MS` | `1000` | Max buffering delay before flushing a partial batch |
| `INFLUXDB_ENABLE_GZIP` | `true` | Compress batched line-protocol payloads with gzip |
| `INFLUXDB_ASYNC_CAPACITY` | `16` | Max concurrent in-flight InfluxDB batch requests per subtask |
| `INFLUXDB_ASYNC_TIMEOUT_SECONDS` | `60` | Async I/O operator timeout per batch |
| `INFLUXDB_REQUEST_TIMEOUT_SECONDS` | `10` | Per-HTTP-request timeout |
| `INFLUXDB_MAX_ATTEMPTS` | `5` | Total write attempts per batch, including the first |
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
the InfluxDB ingestor alongside `sensor-validation-pipeline` (parallelism 6)
and `static-check-pipeline` (parallelism 3). The taskmanagers have 6 slots each
and 3 replicas, for 18 slots total (15 used).

The submitter sets:

- `KAFKA_USERNAME=guardian`
- `KAFKA_PASSWORD_FILE=/run/secrets/kafka_client_password`
- `KAFKA_GROUP_ID=raw-ingestor`
- `RAW_INGESTOR_INPUT_TOPIC=telemetry-validated`
- `JWE_DECRYPT=false`

The Kafka ACL provisioning script grants `User:guardian` read access to that
consumer group. The job also uses the existing `guardian` Kafka topic
permissions to read `telemetry-validated` and publish `telemetry-dlq`.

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
`sensor-validation-pipeline` and `static-check-pipeline`. The InfluxDB UI is at
`http://localhost:8086`; use the configured organization and bucket to inspect
the `sensor_reading` measurement.

If Kafka reports a group authorization error, check the `raw-ingestor` ACL in
`scripts/kafka-init.sh` and inspect the Kafka initialization logs. If writes
fail, check InfluxDB health, the taskmanager's token secret mount, and the
configured organization and bucket. Exhausted transient write retries fail the
Flink task visibly; inspect taskmanager logs and the Flink dashboard for
restarts or backpressure.

## Focused tests

The unit and PyFlink mini-cluster tests for validation, point mapping, and
write retries are in
[`test_raw_ingestor.py`](../../tests/consumer_producer/test_raw_ingestor.py).
Run them with the existing consumer and infrastructure tests:

```powershell
$env:PYTHONPATH = "src"
uv run pytest tests/consumer_producer/test_raw_ingestor.py tests/consumer_producer/test_static_check_job.py tests/infra/test_compose.py tests/infra/test_fluent_bit_filters.py
```

# Flink jobs

The Guardian runtime is four PyFlink jobs plus the standalone Action Taker. They are submitted
by `*-submitter` services in `compose/services/compose.processing.yml`, which call
`flink run` against the JobManager at `jobmanager:8081`.

## Job inventory

| Job | Entry file | Submitter service | Reads | Writes |
|---|---|---|---|---|
| `sensor-validation-pipeline` | `guardian_layer/consumer_producer/kafka_consumer/job.py` | `job-submitter` | `telemetry-ingest` | `telemetry-validated`, `telemetry-dlq`, `processed_readings` |
| `guardian-processor-raw-ingestor` | `.../raw_ingestor_job.py` | `raw-ingestor-submitter` | `telemetry-validated` | InfluxDB `sensor_reading`, `telemetry-dlq` |
| `static-check-pipeline` | `.../static_check_job.py` | `static-check-submitter` | `telemetry-validated` | `model-verification`, `telemetry-anomaly`, `telemetry-confirmation`, `telemetry-dlq` |
| `model-inference-pipeline` | `.../model_inference_job.py` | `model-inference-submitter` | `model-verification` | `telemetry-anomaly`, `telemetry-confirmation`, `telemetry-dlq`, `transformed_windows`, `model_outputs` |

The Action Taker (`guardian_layer/consumer_producer/action_taker/main.py`) is a plain
`confluent-kafka` consumer, not a Flink job.

## Shared infrastructure

`guardian_layer/consumer_producer/kafka_consumer/shared/`:

| Module | Responsibility |
|---|---|
| `kafka.py` | bootstrap constants, keyed record type, `kafka_sink()`, `add_keyed_kafka_sink()`, `get_kafka_properties()` (SASL_SSL/PLAIN, Vault or secret-file credentials) |
| `dlq.py` | `reject()` builds a `DlqRecord` with a coded error |
| `confirmation.py` | `VerdictSigner`, `build_confirmation_verdict()`, `verify_confirmation_verdict()`, `EncryptKeyedJwe` |
| `supabase_sink.py` | batched, idempotent `ON CONFLICT DO NOTHING` writes |

## Flink configuration

From `compose.processing.yml` and the job entrypoints:

| Setting | Value |
|---|---|
| Image | `sensor-flink:1.20`, built from `flink:1.20.1-scala_2.12-java17` + Python 3.11 + `flink-sql-connector-kafka-3.3.0-1.20.jar` |
| Parallelism | 4 default (model inference 3); 2 TaskManagers × 8 slots = 16 slots (TaskManager: 2 GB limit, 3 CPUs) |
| Checkpointing | enabled, 30 000 ms interval; `state.backend.type: hashmap` |
| Restart strategy | `exponential-delay`, 1 s → 1 min |
| State | savepoints/checkpoints on the `flink_checkpoints` / `flink_savepoints` volumes |
| Delivery | at-least-once; idempotent DB sinks and manual Action Taker commits |
| JobManager / TaskManager memory | 1024 m / 2048 m |

Slot accounting: 4 validation + 4 raw ingestion + 4 static check + 3 inference = 15 of 16 slots.

> [!NOTE]
> The CI/development Python package pins `apache-flink==2.3.0` (`pyproject.toml`) while the
> deployed image is Flink 1.20.1. Tests import the 2.3.0 API; the running cluster uses 1.20.1.
> `docs/static-check-job.md` still states parallelism 3 for static check; the current default is 6.

## Common operator pattern

Each job builds a `DataStream` with a chain of `ProcessFunction`s. Each function emits a main
output and a `REJECTED` side output; rejected records go to `telemetry-dlq`. Many operators also
expose a named side output (`ANOMALY`, `CONFIRMATION`, `PREWINDOWED_BATCH`, …) that is routed to a
different Kafka sink. This pattern is what makes the jobs independently restartable: a failure
replays from the last checkpoint and idempotent sinks absorb duplicates.

## Observability

Structured logs come from `guardian_layer.utils.logger.get_logger(__name__)` with
`GUARDIAN_LAYER_LOG_FORMAT=json` set in Compose. Fluent Bit tails the container logs, enriches them
with the compose service name and ships them to `logs-flink-*` / `logs-guardian-*` in OpenSearch.
See [Observability](observability.md) and
[`devops/opensearch-logging-quickref.md`](../devops/opensearch-logging-quickref.md).

## Related

Job pages: [Sensor validation](jobs/sensor-validation.md) · [Static check](jobs/static-check.md) ·
[Model inference](jobs/model-inference.md) · [Raw ingestor](jobs/raw-ingestor.md) ·
[Action taker](action-taker.md) · [Data flow](../overview/data-flow.md)

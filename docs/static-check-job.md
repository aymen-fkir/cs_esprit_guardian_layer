# Static-check job

A PyFlink job that runs the rule-based checks on sensor readings (issue #164). It takes
`StaticCheck` out of the `Orchestrator` and runs it as its own streaming job,
`static-check-pipeline`.

## Data flow

```text
telemetry-ingest ──► sensor-validation-pipeline ──► telemetry-validated
                                                            │
                                                  static-check-pipeline
                                                            │
          invalid message ──────────────► telemetry-dlq
          anomaly ──────────────────────► telemetry-anomaly ──► action_taker
          readings of the other sensors ► model-verification ──► model-inference-pipeline
```

## The checks

The rules themselves are described in [ai/pipelines.md](ai/pipelines.md#staticcheck).

| Label | Raised when | Not checked when | `reading_id` |
| --- | --- | --- | --- |
| `out_of_range` | a value is outside the sensor's range | there is no range | first value outside |
| `spoofed_data` | the sensor's average differs from that of its 5 nearest neighbours by more than 20 % of the range | there is no range, or fewer than 3 neighbours in the window | empty |
| `sensor_is_down` | no reading for 60 s | | empty |

- **Range** (both checks): taken from the sensor's metadata, otherwise from another sensor of the same
  cluster in the window, otherwise from the type's rule (only `water_level` has one:
  0 to 12 m).
- **Neighbours:** the nearest sensors of the same cluster by GPS position, or the whole
  cluster when there is no position.
- **Down and back:** silence is counted in windows, so `sensor_is_down` is reported 60 to
  80 s after the last reading, once per outage. When the sensor sends again, the job
  publishes a record with `label: null`, and `action_taker` reinstates the device. The job
  does not call `StaticCheck.sensor_is_down`, which judges reading timestamps.

## How it processes data

1. **Input check.** Each message must be a valid `Sensor`. Otherwise it goes to the DLQ.
2. **Group by `cluster_id`** (the device type), so one worker holds every sensor of a
   cluster. `spoofed_data` needs that.
3. **20 s windows** in processing time. Readings are kept in Flink keyed state.
4. **At each window close**, run the checks. A sensor with an `out_of_range` or
   `spoofed_data` record has none of its readings from that window forwarded. Readings of
   the other sensors go to `model-verification` unchanged.

- **Checkpoints** every 30 s. Delivery is at-least-once, so duplicates are possible after
  a failure.
- **Start position:** the consumer group's committed offsets. On the very first start,
  only new messages are read.
- **Restarts:** because silence is counted in windows rather than compared with stored
  clock times, a restart does not report every sensor as down.

## Messages

Input, on `telemetry-validated`, and output on `model-verification`, is the `Sensor` JSON:

```json
{"sensor_id":"demo-1","cluster_id":"water_level","value":13.0,"unit":"m",
 "timestamp":"2026-01-01T00:00:00Z","reading_id":"r-demo-1",
 "metadata":{"packet_order":1,"type":"water_level","lower_range":0,"upper_range":12}}
```

`telemetry-anomaly` carries `AnomalyRecord` from `utils/schema.py`, with the fields
`action_taker` reads (`label` is `null` when a sensor is back):

```json
{"device_id":"demo-1","reading_id":"r-demo-1","label":"out_of_range","detected_at":"2026-11-29T17:25:16.598555Z"}
```

`telemetry-dlq` carries the same format as the validation job:

```json
{"error_code":"E300_SCHEMA","detail":"...","raw":{"sensor_id":"demo-1"},"failed_at":"2026-11-29T17:25:16.599006+00:00"}
```

| Code | Meaning |
| --- | --- |
| `E100_DESERIALIZE` | not JSON, or not a JSON object |
| `E300_SCHEMA` | not a valid `Sensor` (missing field, future timestamp, wrong unit, ...) |

## Kafka

All topics have 3 replicas and `min.insync.replicas=2`
([scripts/kafka-init.sh](../scripts/kafka-init.sh)).

| Topic | Partitions | Kept | Job's access (`User:guardian`) |
| --- | --- | --- | --- |
| `telemetry-validated` | 6 | 7 days | read |
| `telemetry-anomaly` | 3 | broker default | write |
| `model-verification` | 6 | 7 days | write |
| `telemetry-dlq` | 3 | 30 days | write |

Consumer group: `guardian-processor-static-check`. It is separate from the
`Orchestrator`'s `guardian-processor`, so each receives every message.

## Configuration

Environment variables of the `static-check-submitter` service, read when the job is
submitted:

| Variable | Default |
| --- | --- |
| `KAFKA_BOOTSTRAP` | set in compose to the 3 brokers |
| `KAFKA_VALIDATED_TOPIC` | `telemetry-validated` |
| `KAFKA_ANOMALY_TOPIC` | `telemetry-anomaly` |
| `KAFKA_VERIFICATION_TOPIC` | `model-verification` |
| `KAFKA_DLQ_TOPIC` | `telemetry-dlq` |
| `STATIC_CHECK_GROUP_ID` | `guardian-processor-static-check` |
| `STATIC_CHECK_PARALLELISM` | `3` |
| `STATIC_CHECK_WINDOW_SECONDS` | `20` |
| `KAFKA_USERNAME`, `KAFKA_PASSWORD_FILE` | `guardian` and its Docker secret |

**Thresholds.** The Flink image bakes in [config/settings.yaml](../config/settings.yaml)
via `GUARDIAN_CONFIG=/opt/flink/usrlib/config/settings.yaml`, so `StaticCheck` and
`PreProcess` stay in sync with the repository config. To override them at runtime,
mount another YAML file into the Flink containers and set `GUARDIAN_CONFIG` to its
path:

```yaml
static_check:
  down_after_seconds: 60.0
  spoof_delta: 0.2
  min_neighbors: 3
```

**Slots.** `sensor-validation-pipeline` uses 6 and this job 3, which is why compose runs
3 TaskManagers with 3 slots each. Raise them together with `STATIC_CHECK_PARALLELISM`.

## Files

| File | Role |
| --- | --- |
| [jobs/static_check/](../src/guardian_layer/consumer_producer/kafka_consumer/jobs/static_check/) | operators & helpers: input check, windows, checks, "down" and "back" |
| [shared/kafka.py](../src/guardian_layer/consumer_producer/kafka_consumer/shared/kafka.py), [shared/dlq.py](../src/guardian_layer/consumer_producer/kafka_consumer/shared/dlq.py) | shared Kafka properties, keyed/unkeyed sinks, and DLQ envelope helpers |
| [static_check_job.py](../src/guardian_layer/consumer_producer/kafka_consumer/static_check_job.py) | Kafka source and keyed sinks, job wiring |
| [Dockerfile.flink](../src/guardian_layer/consumer_producer/kafka_consumer/Dockerfile.flink) | copies `pipelines/`, `config/settings.yaml`, and `log_format.py`; imports the jobs at build time |
| `kafka_consumer/requirements.txt` | adds `polars` and `pywavelets` |
| `models/dataset.py` | type alias that Python 3.11 can read |
| `models/sensor.py`, `utils/schema.py` | `AnomalyRecord`, the message on `telemetry-anomaly` |
| [scripts/kafka-init.sh](../scripts/kafka-init.sh) | `model-verification` topic and permission |
| [docker-compose.processing.yml](../docker-compose.processing.yml) | `static-check-submitter`, 3 TaskManagers |
| `infra/fluent-bit/enrich.lua`, `tests/infra/test_fluent_bit_filters.py` | log routing for the new service |
| `tests/consumer_producer/test_static_check_job.py` | tests of the operators |

## Run it locally

You need Docker and the password files in `secrets/` ([README](../README.md), step 3).
Create them **before** the first `docker compose` command.

```bash
docker network create shared-backend
docker compose -f docker-compose.broker.yml run --rm kafka-init
docker compose -f docker-compose.processing.yml build jobmanager
docker compose -f docker-compose.processing.yml up -d static-check-submitter
```

The Flink UI at <http://localhost:8081> should show `static-check-pipeline` as running.
With `ENVIRONMENT=dev` (the default) the Vault agent stays idle, so no Vault is needed.
To also run the validation job that feeds `telemetry-validated`:

```bash
docker compose -f docker-compose.processing.yml up -d job-submitter
```

## Try it

Open a shell in a broker (`docker exec -it brokers-kafka-1-1 bash`), then:

```bash
printf 'security.protocol=SASL_PLAINTEXT\nsasl.mechanism=PLAIN\nsasl.jaas.config=org.apache.kafka.common.security.plain.PlainLoginModule required username="admin" password="%s";\n' \
  "$(tr -d '\r\n' < /run/secrets/kafka_admin_password)" > /tmp/admin.properties

echo '{"sensor_id":"demo-1","cluster_id":"water_level","value":13.0,"unit":"m","timestamp":"2026-01-01T00:00:00Z","reading_id":"r-demo-1","metadata":{"packet_order":1,"type":"water_level","lower_range":0,"upper_range":12}}' |
  /opt/kafka/bin/kafka-console-producer.sh --bootstrap-server kafka-1:19094 \
    --command-config /tmp/admin.properties --topic telemetry-validated

/opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server kafka-1:19094 \
  --command-config /tmp/admin.properties --topic telemetry-anomaly --from-beginning
```

Expect `out_of_range` for `demo-1` within about 20 s, then `sensor_is_down` 60 to 80 s
later. Stop with Ctrl+C.

## Tests

```bash
uv run pytest tests/consumer_producer/test_static_check_job.py
```

They use fake Flink state, so no cluster is needed: the neighbour deltas match
`process_window`, `action_taker` can parse the anomaly record, bad input gets the right DLQ code, anomalies are separated from clean
readings, and a silent sensor is reported once and then back.

**Two Python versions.** The repository uses Python 3.12, but the Flink image runs 3.11
(PyFlink 1.20 supports nothing newer). Every file the image copies must run on 3.11. The
import step in `Dockerfile.flink` makes the build fail on a syntax error or a missing file
in the code the jobs load. CI tests use PyFlink 2.3.0, while the image runs 1.20.1.

## Known limits

- `action_taker` does not act on `spoofed_data`: it needs 5 alerts in 60 s, and 20 s
  windows give at most 4.
- If the `Orchestrator` also runs, `out_of_range` and `sensor_is_down` are published
  twice. (Its `spoofed_data` never fires, because each of its batches holds one sensor.)
- Windows are in processing time: after downtime, the backlog falls into the first
  windows.
- `model-verification` is consumed by `model-inference-pipeline` ([model-inference-job.md](model-inference-job.md)).

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Brokers keep restarting, log says `tr: read error: Is a directory` | Docker created folders in place of missing password files. Stop Kafka, delete the folders, create the files. |
| Image build fails at `RUN python -B -c` | A file is not copied or a library is missing; the error names it. |
| Job runs but nothing comes out | On its first start it reads only new messages. Send data after it is running. |
| No `spoofed_data` | It needs a range and at least 3 neighbours in the same 20 s window. |

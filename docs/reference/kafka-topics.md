# Kafka topics and ACLs

Provisioned by `infra/kafka/kafka-init.sh` on cluster startup. All topics use replication factor 3,
`min.insync.replicas=2` and lz4 compression. `devices-metadata`, listed in the older README table,
is explicitly deleted as a dead topic.

## Topics

| Topic | Partitions | Retention | Segment cap | Role |
|---|---:|---|---|---|
| `telemetry-ingest` | 6 | 7 d | 1 GiB | Raw signed Twin stream |
| `telemetry-validated` | 6 | 7 d | 1 GiB | Validated `Sensor` stream |
| `model-verification` | 6 | 7 d | 256 MiB | Window batches from static checks |
| `telemetry-anomaly` | 3 | broker default | 256 MiB | Anomalies for the Action Taker |
| `telemetry-confirmation` | 6 | 7 d | 128 MiB | Signed trust verdicts |
| `telemetry-dlq` | 3 | 30 d | 256 MiB | Rejected/corrupt payloads |

## Producers and consumers

| Topic | Produced by | Consumed by |
|---|---|---|
| `telemetry-ingest` | `mocks/twin/twin_service.py` (`User:twin`) | `sensor-validation-pipeline` (`guardian-processor`) |
| `telemetry-validated` | `sensor-validation-pipeline` | `static-check-pipeline`, `guardian-processor-raw-ingestor`, City Brain mock |
| `model-verification` | `static-check-pipeline` | `model-inference-pipeline` |
| `telemetry-anomaly` | `static-check-pipeline`, `model-inference-pipeline` | `action-taker-processor` |
| `telemetry-confirmation` | static-check and model-inference jobs | Twin (`on_telemetry_confirmation`), City Brain (`on_trust_message`) |
| `telemetry-dlq` | all four Flink jobs | `action-taker-processor` |

## ACL matrix

`KAFKA_ALLOW_EVERYONE_IF_NO_ACL_FOUND=false`; super users are `User:broker` and `User:admin`.

| Principal | Read | Write |
|---|---|---|
| `User:twin` | `telemetry-confirmation` | `telemetry-ingest` |
| `User:guardian` | `telemetry-ingest`, `telemetry-validated`, `model-verification` | `telemetry-validated`, `model-verification`, `telemetry-anomaly`, `telemetry-confirmation`, `telemetry-dlq` |
| `User:brain` | `telemetry-confirmation` | — |
| `User:action_taker` | `telemetry-anomaly`, `telemetry-dlq` | — |

Consumer group prefixes: `guardian-processor*`, `raw-ingestor`, `twin-processor`,
`action-taker-processor`.

## Message keys

| Topic | Key | Reason |
|---|---|---|
| `telemetry-ingest`, `telemetry-validated` | `sensor_id` | preserve per-sensor ordering |
| `model-verification`, `telemetry-confirmation` | `cluster_id` / `device_id` as appropriate | spatial windowing / verdict routing |
| `telemetry-anomaly` | `device_id` | Action Taker rules are per device |

## Common helpers

`guardian_layer/consumer_producer/kafka_consumer/shared/kafka.py` defines:

- `BOOTSTRAP`, `VALIDATED_TOPIC`, `DLQ_TOPIC`, `KEYED_RECORD_TYPE` (a `Row` of `[kafka_key, payload]`);
- `kafka_sink()`, `keyed_kafka_descriptor()`, `add_keyed_kafka_sink()`;
- `get_kafka_properties()` — SASL_SSL/PLAIN with Vault- or secret-file supplied credentials.

## Related

[Data flow](../overview/data-flow.md) · [Schemas](schemas.md) ·
[Security](../overview/security.md)

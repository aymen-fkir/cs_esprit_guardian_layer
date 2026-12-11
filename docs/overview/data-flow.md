# Data flow

## Topics

Provisioned by `infra/kafka/kafka-init.sh`, all with replication factor 3, `min.insync.replicas=2`
and lz4 compression. The authoritative reference is [`reference/kafka-topics.md`](../reference/kafka-topics.md).

| Topic | Partitions | Retention | Producer → consumer |
|---|---:|---|---|
| `telemetry-ingest` | 6 | 7 d / 1 GiB | Twin → `sensor-validation-pipeline` |
| `telemetry-validated` | 6 | 7 d / 1 GiB | validation → `static-check-pipeline`, `raw-ingestor` |
| `model-verification` | 6 | 7 d / 256 MiB | static-check → `model-inference-pipeline` |
| `telemetry-anomaly` | 3 | 7 d / 256 MiB | static-check + inference → `action-taker` |
| `telemetry-confirmation` | 6 | 7 d / 128 MiB | Guardian → Twin and City Brain |
| `telemetry-dlq` | 3 | 30 d / 256 MiB | all jobs → `action-taker` |

## Message shapes

| Topic | Payload | Key |
|---|---|---|
| `telemetry-ingest` | Twin JSON: `device_id`, `device_type`, `reading_id`, `value`, `unit`, `ts`, `seq`, `status`, `location`, `zone_id`, `lower_range`, `upper_range`, `sig`. In prod the whole string is a compact JWE. | `sensor_id` |
| `telemetry-validated` | `Sensor.model_dump_json()`: `sensor_id`, `cluster_id`, `value`, `unit`, `timestamp`, `reading_id`, `status`, `metadata{lat,lon,packet_order,type,upper_range,lower_range,zone_id}`, `quality_flags[]`. | `sensor_id` |
| `model-verification` | `window_batch_v1` envelope: `schema`, `cluster_id`, `window_start`, `window_end`, `window_seconds`, `new_reading_ids`, `readings` (or `readings_gz_b64` above 65 536 bytes). | `cluster_id` |
| `telemetry-anomaly` | `AnomalyRecord`: `device_id`, `reading_id`, `label` (nullable), `detected_at`. | `device_id` |
| `telemetry-confirmation` | Signed verdict: `verdict_id`, `reading_id`, `sig_hash`, `device_id`, `state` (`TRUSTED`/`UNTRUSTED`), `trusted`, `trust`, `reasons[]`, `issued_at`, `expires_at`, `sig`. | `device_id` |
| `telemetry-dlq` | `DlqRecord`: `error_code`, `detail`, `raw`, `failed_at`. | varies |

Full schemas are in [`reference/schemas.md`](../reference/schemas.md).

## Stage-by-stage flow

### 1. Validation — `consumer_producer/kafka_consumer/job.py`

`DecryptJwe` (prod) → `ParseJson` → `VerifySignature` → `EnrichAndTransform("twin_v1")` →
`PersistProcessedReadings` → `EncryptJwe` (prod) → Kafka sinks. Each stage has a `REJECTED` side
output. Errors: `E150_NOT_JWE`, `E151_JWE_DECRYPT_FAILED`, `E100_DESERIALIZE`,
`E101_MISSING_DEVICE_ID`, `E200_BAD_SIGNATURE`, `E201_UNKNOWN_DEVICE`.

### 2. Static checks — `.../static_check_job.py`

`DecryptJwe` (prod) → `ParseSensor` → `StaticCheckWindow` (20 s window / 5 s slide, keyed by
`cluster_id`). `check_window()` applies `out_of_range`, `sensor_is_down` (>60 s silence) and
`spoofed_data` (neighbour mean differs by more than `spoof_delta=0.2`, needing ≥3 neighbours).

Outputs: anomalies → `telemetry-anomaly`; `build_confirmation_verdict(trusted=False, ...)`
per newly arrived reading of a flagged sensor → `telemetry-confirmation`; the `window_batch_v1`
envelope → `model-verification`; rejects → `telemetry-dlq`.

### 3. DSP + ML — `.../model_inference_job.py`

`ParseVerificationInput` splits pre-windowed batches and individual `Sensor` rows →
`FeatureBatchWindow` (20 s / 5 s) → Kalman cleaning (`pipelines/denoise.py`) → wavelet/FFT
features (`pipelines/decompose.py`, `pipelines/preprocess.py`) → `TritonAsyncInference` over gRPC
(`AsyncDataStream.unordered_wait`) → `RouteInferenceOutcome`.

`score = 1 − P(normal)`; a verdict fires when `score > threshold_for(sample_count)`. One
`build_confirmation_verdict(trusted=not is_anomaly, trust=1−score, reasons=[label])` is emitted per
reading id. Clean slow readings skipped by the short-window model still receive a `TRUSTED`
verdict. `transformed_windows` and `model_outputs` are persisted with `model_version`.

### 4. Raw telemetry side path — `.../raw_ingestor_job.py`

`DecryptJwe` → `ValidateValidatedReading` → `shard_for_line` → `InfluxBatcher` →
`InfluxAsyncWriter` (line protocol) into bucket `telemetry` / measurement `sensor_reading`. Failed
batches go to the DLQ with `E503_SUPABASE_SINK` for sink failures.

### 5. Containment — `consumer_producer/action_taker/main.py`

`ActionTaker.run()` polls `telemetry-anomaly` and `telemetry-dlq`, decrypts if required,
`Rules.decide()` maps labels to a containment action and `ActionExecutor.execute()` calls the
Twin's MCP tools. Offsets are committed manually, so an MCP outage rewinds the consumer instead
of losing work.

## Delivery and replay semantics

- Flink uses checkpoints every 30 s and at-least-once sinks; Kafka messages may be replayed.
- Database sinks use `ON CONFLICT DO NOTHING` with unique keys (`reading_id`,
  `(sensor_id, window_end)`, `(transformed_window_id, model_name, model_version)`) so replay is
  idempotent.
- The City Brain holds readings until a verdict arrives; a missing verdict is therefore a
  fail-closed condition, not a fail-open one.

## DLQ error codes

| Range | Meaning |
|---|---|
| `E1xx` | Deserialisation / JWE failures |
| `E2xx` | Signature verification and forgery |
| `E3xx` | Schema violations |
| `E4xx` | Validation failures |
| `E500` / `E502` / `E504` | Triton unreachable / inference error / timeout |
| `E503` | Supabase sink failure |

## Related

[Topics reference](../reference/kafka-topics.md) · [Flink jobs](../architecture/flink-jobs.md) ·
[Trust and cryptography](security.md)

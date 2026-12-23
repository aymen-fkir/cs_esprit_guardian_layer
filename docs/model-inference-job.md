# Model-inference job

A PyFlink job (`model-inference-pipeline`) that reads clean `Sensor` readings from
`model-verification`, builds the 20 `short_window` features per fast sensor on 20 s
processing-time windows, sends each 20 s batch to Triton (`short_window`) using
**Async I/O + gRPC** (`AsyncDataStream.unordered_wait` + `grpc.aio`), and publishes
anomalies to `telemetry-anomaly`.

## Data flow

```text
telemetry-validated ──► static-check-pipeline ──► model-verification
                                                          │
                                                model-inference-pipeline
                                                          │
          invalid message ──────────────────► telemetry-dlq
                                                          │
                                                FeatureBatchWindow (20 s, keyed by cluster_id)
                                                          │  (N x 20 FP32 batch + metadata)
                                                TritonAsyncInference (Async I/O + grpc.aio)
                                                          ├──► Supabase: transformed_windows (TransformedWindow)
                                                          ├──► Triton gRPC (triton:8001, short_window FIL)
                                                          ├──► Supabase: model_outputs (ModelOutput)
          Triton / Supabase failure ────────► telemetry-dlq (signal + reason)
          anomalous verdict ────────────────► telemetry-anomaly ──► action_taker
```

## How it processes data

1. **Input check.** Each message on `model-verification` is validated as plain `Sensor`
   JSON via `ParseSensor`. Invalid messages go to `telemetry-dlq` (`E100_DESERIALIZE` /
   `E300_SCHEMA`).
2. **20 s feature batching (`FeatureBatchWindow`).** Keyed by `cluster_id` with
   checkpointed Flink keyed state:
   - Filters finite values and deduplicates per sensor (`PreProcess.finite` / `deduplicate`).
   - Filters fast sensors (`sample_count / window_seconds >= short_window_min_rate`, default
     `0.5` readings/s = 10 readings in 20 s). Slow sensors are skipped and left to the 24 h
     long-window batch job.
   - Computes the 20 `short_window` features in training column order (`counter_keys` +
     `PreProcess.short_features`, including Kalman cleaning and native-grid FFT) and emits
     one FP32 batch per cluster window.
3. **Async I/O + gRPC inference (`TritonAsyncInference`).**
   - Attached via PyFlink's `AsyncDataStream.unordered_wait` on PyFlink 2.2+ (with a
     dedicated `asyncio` event-loop adapter `TritonAsyncProcessAdapter` on PyFlink 1.20.x).
   - Sends raw little-endian FP32 tensors (`raw_input_contents`) over `grpc.aio` to
     `/inference.GRPCInferenceService/ModelInfer` (`triton:8001`), chunking batches larger
     than `max_batch_size` (`1024`) concurrently via `asyncio.gather`.
   - Converts output probabilities (`[P(normal), P(sensor_malfunction), P(not_sensor_data)]`)
     via `score = 1 - P(normal)` and applies the nearest rate threshold from the
     `meta.json` next to the version Triton serves
     (`/triton/production/<model>/<version>/meta.json`, mounted read-only). A served
     version without `meta.json` stops the job. When Triton answers with a version
     whose `meta.json` Flink never read and can't find, that batch goes to the DLQ;
     no threshold is guessed. The highest version folder is checked on every batch,
     so a deploy or rollback switches the meta without restarting the job.
   - Emits an `AnomalyRecord` (keyed by `device_id`) to `telemetry-anomaly` whenever
     `score > threshold`.
4. **Failure semantics (DLQ with signal & reason).** Transient gRPC errors
   (`UNAVAILABLE`, `DEADLINE_EXCEEDED`, `RESOURCE_EXHAUSTED`, `ABORTED`) are retried with
   exponential backoff. If Triton remains unreachable, times out, or returns an invalid
   response, `TritonAsyncInference` logs an explicit `ERROR` with `signal` and `reason`
   and routes the failed batch to `telemetry-dlq` (via `RouteInferenceOutcome`) so the
   streaming pipeline stays healthy without dropping failure visibility:

   | `signal` | `error_code` | Trigger |
   | --- | --- | --- |
   | `TRITON_UNREACHABLE` | `E500_TRITON_UNREACHABLE` | Triton unreachable / `UNAVAILABLE` after retries |
   | `TRITON_TIMEOUT` | `E504_TRITON_TIMEOUT` | gRPC `DEADLINE_EXCEEDED` or Async I/O timeout |
   | `TRITON_INFERENCE_ERROR` | `E502_TRITON_INFERENCE` | Non-retryable gRPC error, malformed output, or no `meta.json` for the version that answered |
   | `SUPABASE_SINK_ERROR` | `E503_SUPABASE_SINK` | Supabase PostgreSQL write failure after retries |

   The `E5xx` prefix keeps records parseable by `action_taker`'s `DlqRecord` without
   falsely quarantining or isolating sensors during an inference or database outage.
   A Supabase write error never blocks anomaly alerts from reaching `telemetry-anomaly`.

5. **Supabase persistence (`TransformedWindow` & `ModelOutput`).**
   - `transformed_windows` (via `TRANSFORM_DATABASE_URL`, role `transform_writer`, or
     fallback `GUARDIAN_DATABASE_URL`): stores `sensor_id`, `window_start`, `window_end`,
     and `features` (all 20 model features + `sample_count` + `metadata` including
     `cluster_id`, `unit`, `sensor_type`, GPS coordinates, ranges, `zone_id`, reading IDs,
     and timestamps).
   - `model_outputs` (via `INFERENCE_DATABASE_URL`, role `inference_writer`, or fallback
     `GUARDIAN_DATABASE_URL`): stores every scored sensor's `transformed_window_id` FK,
     `sensor_id`, `window_end`, `score`, `is_anomaly`, `model_name`, Triton-served
     `model_version`, and `mlflow_run_id`.
   - Writes run asynchronously via `asyncio.to_thread` with `ON CONFLICT DO NOTHING`
     idempotency and psycopg3 `prepare_threshold=None` for Supabase pooler compatibility.

## Configuration

Environment variables of `model-inference-submitter` (read at submission time):

| Variable | Default |
| --- | --- |
| `KAFKA_BOOTSTRAP` | set in compose to the 3 brokers |
| `KAFKA_VERIFICATION_TOPIC` | `model-verification` |
| `KAFKA_ANOMALY_TOPIC` | `telemetry-anomaly` |
| `KAFKA_DLQ_TOPIC` | `telemetry-dlq` |
| `MODEL_INFERENCE_GROUP_ID` | `guardian-processor-model-inference` |
| `MODEL_INFERENCE_PARALLELISM` | `3` |
| `MODEL_INFERENCE_WINDOW_SECONDS` | `20` |
| `TRITON_GRPC_URL` | `triton:8001` |
| `TRITON_MODEL_NAME` | `short_window` |
| `TRITON_MODEL_VERSION` | unset (uses `model_version` returned by Triton) |
| `MODEL_MLFLOW_RUN_ID` | `MLFLOW_RUN_ID` or `"unknown"` |
| `GUARDIAN_DATABASE_URL` | optional unified Supabase PostgreSQL URL |
| `TRANSFORM_DATABASE_URL` | `transform_writer` URL (falls back to `GUARDIAN_DATABASE_URL`) |
| `INFERENCE_DATABASE_URL` | `inference_writer` URL (falls back to `GUARDIAN_DATABASE_URL`) |
| `SUPABASE_SINK_RETRIES` | `3` |
| `SUPABASE_SINK_BACKOFF_S` | `0.5` |
| `TRITON_MAX_BATCH_SIZE` | `triton_export.max_batch_size` (`1024`) |
| `TRITON_REQUEST_TIMEOUT_S` | `triton_export.request_timeout_s` (`30.0`) |
| `TRITON_RETRIES` | `triton_export.retries` (`3`) |
| `TRITON_BACKOFF_S` | `triton_export.backoff_s` (`1.0`) |
| `MODEL_INFERENCE_ASYNC_CAPACITY` | `100` |
| `MODEL_INFERENCE_ASYNC_TIMEOUT_S` | `60.0` |
| `MODEL_META_PATH` | unset: `/triton/production/<model>/<highest version>/meta.json` |
| `MODEL_INFERENCE_THRESHOLD` | unset (uses `meta.json` rate thresholds) |
| `MODEL_INFERENCE_MIN_RATE` | `inference.short_window_min_rate` (`0.5`) |

## Run it locally

Ensure Kafka ACLs are updated (`User:guardian` needs `Read` on `model-verification`) and
Triton is serving `short_window` on gRPC port `8001`:

```bash
docker compose -f docker-compose.broker.yml run --rm kafka-init
docker compose -f docker-compose.processing.yml build jobmanager
docker compose -f docker-compose.processing.yml up -d model-inference-submitter
```

## Tests

```bash
uv run pytest tests/consumer_producer/test_model_inference_job.py
```

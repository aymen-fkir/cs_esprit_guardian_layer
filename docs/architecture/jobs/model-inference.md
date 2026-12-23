# Model-inference pipeline

**Job:** `model-inference-pipeline` · **Entry:**
`src/guardian_layer/consumer_producer/kafka_consumer/model_inference_job.py::main` ·
**Consumes:** `model-verification` (group `guardian-processor-model-inference`, starting from
`committed_offsets(LATEST)`) ·
**Produces:** `telemetry-anomaly`, `telemetry-confirmation`, `telemetry-dlq` ·
**Writes:** `transformed_windows`, `model_outputs`.

This job performs DSP feature extraction and asynchronous Triton inference for fast sensors.

## Pipeline

| Stage | Implementation | Notes |
|---|---|---|
| Parse | `jobs/model_inference/operators/parse.py::ParseVerificationInput` | splits `REJECTED`; `PREWINDOWED_BATCH` side output for `window_batch_v1`; individual `Sensor` rows go to `FeatureBatchWindow` (20 s / 5 s) |
| Features | `helpers/features.py`, `pipelines/preprocess.py::PreProcess`, `pipelines/denoise.py` (Kalman), `pipelines/decompose.py::Decompose` | 20 `short_window` features in training column order; `EXPECTED_KEYS` guards order |
| Encode | `helpers/batch_codec.py`, `helpers/metadata.py` | builds the raw FP32 matrix and loads `ModelMeta` |
| Inference | `jobs/model_inference/client/triton_grpc.py::TritonAsyncInference` | `AsyncDataStream.unordered_wait`, gRPC to `triton:8001`, `/inference.GRPCInferenceService/ModelInfer`, `raw_input_contents`, chunks >1024 |
| Route | `operators/router.py::RouteInferenceOutcome` | `OUTCOME_ANOMALY` → anomalies, `OUTCOME_CONFIRMATION` → confirmations, `OUTCOME_DLQ` → rejects |
| Persist | `shared/supabase_sink.py::SupabaseInferenceSink` | `transformed_windows` (feature JSONB) + `model_outputs` (score, `is_anomaly`, `model_version`, `mlflow_run_id`) |

## Verdict logic

In `operators/async_inference.py`:

```text
score      = 1 − P(normal)
is_anomaly = score > threshold_for(sample_count)
label      = meta.classes[class_index − 1]        # class 0 is normal
trust      = 1 − score
```

One `build_confirmation_verdict(trusted=not is_anomaly, trust=trust, reasons=[label])` is emitted
per reading id. `operators/batch_window.py` also emits `TRUSTED` verdicts for clean slow readings
that the short-window model skips, so every reading gets a verdict.

`threshold_for(sample_count)` picks the nearest sampling rate on a log scale from the model's
`rate_thresholds` in `meta.json` (shipped short model has rates 1.0 and 10.0 readings/s).
The `meta.json` is the one of the version named in Triton's reply, so a deploy in progress never
judges one version's scores with another version's thresholds. If that file is missing, the batch
goes to `telemetry-dlq`.

## Failure modes

| Code | Meaning |
|---|---|
| `E500` / `TRITON_UNREACHABLE` | Triton gRPC endpoint unavailable |
| `E502` / `TRITON_INFERENCE_ERROR` | inference returned an error |
| `E504` / `TRITON_TIMEOUT` | inference exceeded the timeout |
| `E503` / `SUPABASE_SINK_ERROR` | database persistence failed |

Async capacity is 100 with a 60 s timeout; chunks larger than 1024 rows are split for FIL's
`max_batch_size`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `TRITON_GRPC_URL` | `triton:8001` | inference endpoint |
| `TRITON_MODEL_NAME` | `short_window` | served model |
| `MODEL_META_PATH` | served version's `meta.json` in `/triton/production` | threshold and key order |
| `KAFKA_VERIFICATION_TOPIC` | `model-verification` | source |
| `KAFKA_ANOMALY_TOPIC`, `KAFKA_CONFIRMATION_TOPIC`, `KAFKA_DLQ_TOPIC` | — | sinks |
| `JWE_DECRYPT`, `JWE_ENCRYPT_CONFIRMATION` | off in dev | prod crypto gates |

## Related

[Data flow](../../overview/data-flow.md) · [Static check](static-check.md) ·
[AI inference](../../ai/inference.md) ·
[original `model-inference-job.md`](../../model-inference-job.md)

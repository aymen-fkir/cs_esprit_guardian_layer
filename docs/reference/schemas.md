# Domain schemas

## Sensor

`guardian_layer/models/sensor.py`; produced by `data_transformer/transformer/twin_v1.py::TwinToGuardian.transform()`
and validated by `utils/sensor_verification.py::SensorValidator`.

| Field | Meaning |
|---|---|
| `sensor_id` | stable device identifier |
| `cluster_id` | spatial neighbourhood key |
| `value`, `unit` | measurement |
| `timestamp`, `reading_id` | event time and unique id |
| `status` | device status |
| `metadata` | `lat`, `lon`, `packet_order`, `type`, `upper_range`, `lower_range`, `zone_id` |
| `quality_flags` | list of flags added by checks |

## Twin payload (`telemetry-ingest`)

`device_id`, `device_type`, `reading_id`, `value`, `unit`, `ts`, `seq`, `status`, `location`,
`zone_id`, `lower_range`, `upper_range`, `sig`. The signature covers the canonical JSON of all
fields except `sig`. In production the payload is a compact JWE string.

## Verdict (`telemetry-confirmation`)

Built by `consumer_producer/kafka_consumer/shared/confirmation.py::build_confirmation_verdict()`.

| Field | Meaning |
|---|---|
| `verdict_id` | `v-…` unique id |
| `reading_id` | reading being judged |
| `device_id` | target device |
| `state` | `TRUSTED` or `UNTRUSTED` |
| `trusted` | boolean mirror of state |
| `trust` | 0.97 / 0.02 default, or `round(1−score, 2)` |
| `reasons` | anomaly labels |
| `issued_at`, `expires_at` | TTL defaults to 60 s |
| `sig`, `sig_hash` | Ed25519 signature and `sha256(sig)[:16]` |

Canonical signed fields: `device_id`, `expires_at`, `issued_at`, `reading_id`, `reasons`, `state`,
`trust`, `verdict_id`.

## AnomalyRecord (`telemetry-anomaly`)

`device_id`, `reading_id`, `label` (nullable — null signals recovery), `detected_at`.

## DlqRecord (`telemetry-dlq`)

`error_code`, `detail`, `raw`, `failed_at`. See the DLQ code table in [Data flow](../overview/data-flow.md).

## Window batch (`model-verification`)

`window_batch_v1` envelope: `schema`, `cluster_id`, `window_start`, `window_end`,
`window_seconds`, `new_reading_ids`, and either `readings` or `readings_gz_b64` when the payload
exceeds 65 536 bytes.

## Persistence records

| Model | Key fields | Table |
|---|---|---|
| `ProcessedReading` | `reading_id`, `sensor_id`, `cluster_id`, `timestamp`, `value`, `metadata`, `quality_flags` | `processed_readings` |
| `TransformedWindowRecord` | `sensor_id`, `window_start`, `window_end`, `features` | `transformed_windows` |
| `ModelOutputRecord` | `transformed_window_id`, `score`, `is_anomaly`, `model_name`, `model_version`, `mlflow_run_id` | `model_outputs` |

## Model artefacts

`BaselineModel.save()` writes two files:

- `model.json` — XGBoost's own JSON format (no pickle execution on load);
- `meta.json` — `method`, `threshold`, `keys`, `classes`, `rate_thresholds` (string keys),
  `window_seconds`, `cleaning`.

The MLOps path instead uses MLflow model directories containing an `MLmodel` file with flavor
metadata, loaded by `guardian_layer/mlops/model_loading/load.py` and exported to UBJ for Triton.

## Anomaly labels

`out_of_range`, `sensor_is_down`, `spoofed_data` (static checks); `sensor_malfunction`,
`not_sensor_data` (ML classes, class 0 = normal).

## Related

[Data flow](../overview/data-flow.md) · [Storage](../overview/storage.md) ·
[Inference docs](../ai/inference.md)

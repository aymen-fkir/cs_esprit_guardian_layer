# Static-check pipeline

**Job:** `static-check-pipeline` · **Entry:**
`src/guardian_layer/consumer_producer/kafka_consumer/static_check_job.py::main` ·
**Consumes:** `telemetry-validated` (group `guardian-processor-static-check`) ·
**Produces:** `model-verification`, `telemetry-anomaly`, `telemetry-confirmation`, `telemetry-dlq`.

The deterministic rule layer. Exact, explainable checks fire before any ML inference; flagged
readings receive an `UNTRUSTED` verdict immediately rather than waiting for a model.

## Pipeline

```text
telemetry-validated → DecryptJwe (prod) → ParseSensor → StaticCheckWindow
                                              ├─ main ─→ window_batch_v1 → model-verification
                                              ├─ ANOMALY ─→ telemetry-anomaly
                                              ├─ CONFIRMATION ─→ telemetry-confirmation
                                              └─ REJECTED ─→ telemetry-dlq
```

`StaticCheckWindow` (`jobs/static_check/operators/window.py`) is keyed by `cluster_id`, uses a
20 s processing-time window with a 5 s slide, and keeps Flink keyed state for `window_readings`,
`window_buckets` (bucketed-sliding optimisation), `silent_windows` and `window_timer`.

On each slide, `helpers/checks.py::check_window()` calls:

| Check | Source | Rule |
|---|---|---|
| `out_of_range` | `pipelines/preprocess.py::PreProcess.resolve_range()` and `static_check.py::StaticCheck.out_of_range()` | value outside the device/cluster physical range (e.g. `water_level` 0–12 m) |
| `sensor_is_down` | `static_check.py::_count_silence()` | no reading for more than `down_after_seconds: 60.0`; reported 60–80 s after the last reading, once per outage |
| `spoofed_data` | `static_check.py::StaticCheck.spoofed_data()` and `PreProcess.spatial_window_features()` | neighbour mean differs by more than `spoof_delta: 0.2` of range, with at least `min_neighbors: 3` neighbours |

Recovery (`label: null`) is emitted when a previously down sensor reports again.

## Outputs

- **Anomaly** → `AnomalyRecord` JSON (`device_id`, `reading_id`, `label`, `detected_at`) →
  `telemetry-anomaly`, keyed by `device_id`.
- **Confirmation** → `build_confirmation_verdict(trusted=False, reasons=[...])` for each newly
  arrived reading of a flagged sensor → `telemetry-confirmation`.
- **Main** → `window_batch_v1` envelope holding `readings` (or `readings_gz_b64` above 65 536
  bytes), `new_reading_ids`, window bounds and `window_seconds` → `model-verification`, keyed by
  `cluster_id`. With `STATIC_CHECK_EMIT_BATCH=false` the legacy mode emits individual `Sensor`
  rows keyed by `sensor_id`.
- **Rejects** → `telemetry-dlq`.

All three outputs may pass through `EncryptKeyedJwe`; confirmations default to peer `twin`,
anomalies and DLQ to `guardian`.

## Configuration

| Variable / key | Default | Meaning |
|---|---|---|
| `STATIC_CHECK_WINDOW_SECONDS` / `STATIC_CHECK_SLIDE_SECONDS` | 20 / 5 | window sizing |
| `STATIC_CHECK_PARALLELISM` | 6 | job parallelism |
| `STATIC_CHECK_EMIT_BATCH` | true | window batch vs legacy rows |
| `down_after_seconds` (`config/settings.yaml`) | 60.0 | silence threshold |
| `spoof_delta`, `min_neighbors` | 0.2, 3 | spatial spoof rule |

> [!NOTE]
> The kept document [`../../static-check-job.md`](../../static-check-job.md) describes the same
> job but still states parallelism 3 and 3 TaskManagers with 3 slots. The current Compose file
> uses 8 slots per TaskManager and `STATIC_CHECK_PARALLELISM=6`.

## Related

[Data flow](../../overview/data-flow.md) · [Model inference](model-inference.md) ·
[AI pipelines: StaticCheck](../../ai/pipelines.md#staticcheck)

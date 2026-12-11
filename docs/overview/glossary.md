# Glossary

| Term | Meaning |
|---|---|
| **Layer 1 / Digital Twin** | Source of sensor telemetry; in this repo, `mocks/twin` with 42 devices across 7×6 zones. |
| **Layer 2 / City Brain** | Supervisory consumer that executes municipal actuation only after a signed verdict; `mocks/brain`. |
| **Layer 3 / Guardian** | This project: the zero-trust ingestion, checking, inference and containment gate. |
| **Sensor** | Canonical reading model (`guardian_layer/models/sensor.py`) with `sensor_id`, `cluster_id`, value, timestamp, metadata and quality flags. |
| **Cluster** | Spatial grouping of sensors; the key used for static-check and inference windows so neighbours can be compared. |
| **Verdict** | Ed25519-signed message on `telemetry-confirmation` with `state` `TRUSTED`/`UNTRUSTED`, `trust`, `reasons[]` and a TTL. |
| **Holding state** | `WAITING_FOR_GUARDIAN_TRUST` — the Brain's fail-closed buffer for unverified readings. |
| **DLQ** | `telemetry-dlq`; rejected payloads with coded errors (`E1xx`–`E5xx`) consumed by the Action Taker. |
| **Anomaly label** | `out_of_range`, `sensor_is_down`, `spoofed_data`, `sensor_malfunction`, `not_sensor_data` (or null on recovery). |
| **Short window** | 20 s processing-time window, 5 s slide; features from Kalman cleaning + FFT/wavelet decomposition; `short_window` model for sensors ≥0.5 readings/s. |
| **Long window** | 24 h feature grid (300 s buckets); `long_window_24h` model for slow sensors and drift. |
| **Robust z-score** | `(values − median) / (1.4826 × MAD)`; scale-free feature normalisation. |
| **DWT / subband** | Discrete wavelet transform; energies `d1`, `d2`, `d3` used as features. |
| **Rate threshold** | Per-sampling-rate decision threshold stored in a model's `meta.json`; nearest rate is selected at inference. |
| **JWE** | JSON Web Encryption (RFC 7516) used for directional payload encryption in production. |
| **Vault Agent** | Sidecar that authenticates via AppRole and renders current and previous KV v2 secrets every 30 s. |
| **MCP tool** | An operation exposed by the Twin over mTLS MCP: queries, actuation or containment (`isolate_device`, `quarantine_device`, `rollback_reading`, …). |
| **Approval status** | MLflow registry tag driving the gate: `unchecked → pending → approved → deployable → deployed`, with `rejected`/`expired` branches. |
| **FIL** | Triton's Forest Inference Library backend used to serve exported XGBoost models. |
| **UBJ** | Universal Binary JSON — the XGBoost format exported for Triton (`model.ubj`). |
| **At-least-once** | Flink/Kafka delivery guarantee; mitigated by idempotent database sinks. |

## Related

[Project overview](project.md) · [Tech stack](tech-stack.md) · [Architecture](architecture.md)

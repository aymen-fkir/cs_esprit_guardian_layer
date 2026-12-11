# Architecture

This page is the map. Details live in [Data flow](data-flow.md), [Security](security.md),
[Storage](storage.md) and the `architecture/jobs/` pages.

## System context

```text
 Layer 1 — Digital Twin                 Layer 3 — Guardian (this repo)        Layer 2 — City Brain
 ┌────────────────────────┐      ┌──────────────────────────────────┐    ┌────────────────────────┐
 │ mock twin service      │      │ Kafka (6 topics)                 │    │ mock brain service     │
 │ 42 devices, 7×6 zones  │─────>│   ↓ sensor-validation-pipeline    │    │                        │
 │ Ed25519 device keys    │      │   ↓ static-check-pipeline         │    │ WAITING_FOR_           │
 │ MCP :8740/mcp (mTLS)   │<─────│   ↓ model-inference-pipeline      │───>│ GUARDIAN_TRUST         │
 │ containment tools      │      │   ↓ action-taker (MCP calls)      │    │ TRUSTED → optimize     │
 └────────────────────────┘      │   ↘ raw-ingestor → InfluxDB       │    │ UNTRUSTED → incident   │
                                 │   ↘ Supabase (3 tables)            │    └────────────────────────┘
                                 │   ↘ Fluent Bit → OpenSearch/Grafana│
                                 └──────────────────────────────────┘
```

The Guardian is a **gate**: the Brain will not act until a signed verdict arrives. Containment
(quarantine / isolate / rollback) is performed by the Guardian through the Twin's MCP tools.

## Guardian internal topology

The runtime is four PyFlink jobs plus one standalone microservice, all defined in
`compose/services/compose.processing.yml`:

| Job | Reads | Writes | Group / parallelism |
|---|---|---|---|
| `sensor-validation-pipeline` | `telemetry-ingest` | `telemetry-validated`, `telemetry-dlq`, `processed_readings` | `guardian-processor`, 6 |
| `guardian-processor-raw-ingestor` | `telemetry-validated` | InfluxDB `sensor_reading`, `telemetry-dlq` | `raw-ingestor`, 6 |
| `static-check-pipeline` | `telemetry-validated` | `model-verification`, `telemetry-anomaly`, `telemetry-confirmation`, `telemetry-dlq` | `guardian-processor-static-check`, 6 |
| `model-inference-pipeline` | `model-verification` | `telemetry-anomaly`, `telemetry-confirmation`, `telemetry-dlq`, `transformed_windows`, `model_outputs` | `guardian-processor-model-inference`, 3 |
| `action-taker` (not Flink) | `telemetry-anomaly`, `telemetry-dlq` | MCP containment calls | `action-taker-processor` |

Each Flink job uses checkpointing (30 s), at-least-once delivery and a `REJECTED` side output that
feeds the DLQ with a coded error. See [Flink jobs](../architecture/flink-jobs.md).

## Deployment topology

Compose is split into service files plus environment overlays, glued together by two root files:

- **Development** — `docker-compose.dev.yml` includes broker, processing, monitoring, triton and
  mock-twin stacks. JWE is off, logs are debug, the Action Taker is in dry-run and sources are
  bind-mounted.
- **Production** — `docker-compose.prod.yml` includes processing, monitoring, triton, mlops and
  airflow. It expects an external `KAFKA_BOOTSTRAP`, enables JWE and strict Vault TLS, runs a live
  Action Taker and uses baked images with `restart: always`.

All stacks share the external Docker network `shared-backend`. The full service/volume/secret
inventory is in [Compose topology](../deployment/compose-topology.md); the OpenStack broker
deployment is in [`RUN_DEPLOYMENT.md`](../RUN_DEPLOYMENT.md).

## MLOps lifecycle

```text
Airflow train_short_models / train_long_models (02:00 / 03:00 UTC)
  → build_dataset → train_and_publish → MLflow version (approval_status=unchecked)
  → comparison gate re-scores production on the same data → pending + candidate alias
  → reviewer approves in the MLflow UI → approved
  → HMAC-signed MLflow webhook → Airflow triton_export DAG
  → export to FIL/UBJ, parity check against Triton (atol 1e-5) → deployable → validated
  → deploy_model DAG: snapshot → backup → stage → health check → aliases → deployed
  → reconcile_triton (hourly) compares Triton READY versions with the production alias
```

Any failure in export/deploy rolls back the previous volume and aliases and emails the gate
reviewers. See [MLOps lifecycle](../mlops/overview.md).

## Configuration model

Three mechanisms, deliberately separated (see [Configuration](../getting-started/configuration.md)):

1. **YAML-only application settings** — `guardian_layer.utils.config.Settings` reads
   `config/settings.yaml` (override with `GUARDIAN_CONFIG`); environment variables for the fields
   themselves are intentionally ignored.
2. **Environment overlays** — Flink jobs and Action Taker read env vars from `compose/env/*.yml`
   and the root Compose files.
3. **Secrets** — file-based Docker secrets under `secrets/` and Vault Agent templates rendered
   into `/vault/secrets`.

## Where to go next

[Tech stack](tech-stack.md) · [Data flow](data-flow.md) · [Security](security.md) ·
[Storage](storage.md) · [Flink jobs](../architecture/flink-jobs.md)

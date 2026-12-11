# Project overview

## What this project is

The **Guardian Layer (Layer 3)** is an active, zero-trust edge security and anomaly-detection
gatekeeper in a three-layer urban monitoring architecture:

- **Layer 1 — Digital Twin.** Physical and virtual sensor transducers for stormwater drainage,
  power distribution and arterial traffic. In this repository the Twin is a deterministic mock
  (`mocks/twin/twin_service.py`, `mocks/twin/city_simulation.py`) exposed over MCP.
- **Layer 3 — Guardian Layer (this project).** Untrusted stream ingestion, deterministic static
  checks, digital signal processing, dual-horizon machine-learning inference, relational
  persistence and automated containment.
- **Layer 2 — City Brain.** Municipal supervisory control and autonomous actuation. It holds
  incoming telemetry in `WAITING_FOR_GUARDIAN_TRUST` and acts only after receiving an Ed25519-signed
  verdict from the Guardian (`mocks/brain/brain_service.py`).

The Guardian is therefore **a gate, not a controller**: it decides whether readings may be trusted
and asks the Twin, through MCP, to contain devices. It never performs city actuation itself.

## What the Guardian does

For every reading that enters the platform:

1. **Ingest and validate.** Verify the Twin's Ed25519 signature, parse the payload, transform it
   into the canonical `Sensor` model, persist it and forward it (or reject it to a DLQ).
2. **Apply deterministic rules.** Out-of-range values, sensor silence and spatial cluster
   spoofing are caught by exact, explainable checks.
3. **Extract scale-free features.** Short windows use Kalman cleaning plus wavelet/FFT energy
   subbands, robust z-scores and shape measures; slow sensors use a 24 h feature grid.
4. **Run two ML horizons.** A 20 s `short_window` model for fast sensors and a 24 h
   `long_window_24h` model for slow sensors; both are XGBoost classifiers saved as JSON.
5. **Persist evidence.** `processed_readings`, `transformed_windows` and `model_outputs` carry
   model-version attribution so every verdict is reproducible.
6. **Dispatch zero-trust verdicts.** Signed `TRUSTED` / `UNTRUSTED` messages go to
   `telemetry-confirmation`; anomalies go to `telemetry-anomaly` for the Action Taker.
7. **Observe everything.** Structured, secret-redacted logs are shipped through Fluent Bit to
   OpenSearch and visualised in Grafana.

The stages above are now distributed over **four Apache Flink jobs plus a standalone Action
Taker** — see [Architecture](architecture.md) and [Data flow](data-flow.md). The older single
orchestrator described in the root README no longer exists in source.

## Design principles

| Principle | Consequence |
|---|---|
| Rules first, model last | Exact checks handle range/silence/spoof; the model learns only what rules cannot. |
| Two time horizons | Fast sensors (≥0.5 readings/s) get a 20 s verdict; slow sensors wait for the 24 h batch. |
| Scale-free features | Robust z-scores, energy shares and shape statistics let one model judge different sensor types; absolute range stays a rule. |
| Rules over thresholds per rate | Each saved model stores one threshold per sampling rate and picks the nearest. |
| Cryptographic non-repudiation | Inbound readings and outbound verdicts are Ed25519-signed; transport payloads are JWE-encrypted in production. |
| Least privilege | Dedicated SASL users with topic-scoped ACLs, scoped Vault AppRoles, per-service database roles and RLS. |

## Standards alignment

- **ISO/IEC 42001:2023 (AI management system):** data provenance, scale-free wavelet
  normalisation, `model_version` lineage, and a false-alarm budget of <0.04 per sensor-day.
- **NIST SP 800-207 (Zero Trust):** City Brain holding state prevents unverified readings from
  triggering city actuations.
- **NIST SP 800-57 / Ed25519:** asymmetric signatures on ingest and confirmation streams.
- **Least privilege:** topic-scoped SASL, database RLS and Docker/Vault secrets, internal ports
  bound to `127.0.0.1`.

## Scope and non-goals

- In this repository Layers 1 and 2 are **mocks used for integration testing**, not production
  systems. Their code lives under `mocks/`.
- Research notebooks and their results live under `research/`; the index is
  [`research/README.md`](../../research/README.md).
- Production brokers are deployed separately on OpenStack; see
  [`RUN_DEPLOYMENT.md`](../RUN_DEPLOYMENT.md).

## Where to go next

[Tech stack](tech-stack.md) · [Architecture](architecture.md) ·
[Expected results](../research/expected-results.md) ·
[Getting started](../getting-started/local-setup.md)

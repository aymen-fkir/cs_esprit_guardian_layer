# Guardian Layer (Layer 3) (First Place winner in Tsyp Cs challenge) 
## Zero-Trust Intelligent Security Perimeter for Municipal IoT Infrastructure

The **Guardian Layer** is an active, zero-trust edge security and anomaly detection gatekeeper in a 3-layer urban monitoring architecture:
- **Layer 1: Digital Twin** — Physical & virtual sensor transducers (stormwater drainage, power distribution, arterial traffic).
- **Layer 3: Guardian Layer** — Untrusted stream ingestion gate, digital signal processing (DSP) wavelet decomposition, dual-horizon XGBoost AI inference, relational persistence, and automated FastMCP containment.
- **Layer 2: City Brain** — Municipal supervisory control and autonomous actuation. Operates in a zero-trust holding state (`WAITING_FOR_GUARDIAN_TRUST`), executing city actuations only upon receiving an Ed25519-signed trust verdict from the Guardian.

## Quick start — read this first

This README has two running modes and **one environment file per mode**. Create both before starting anything:

```bash
cp .env.example .env        # fallback used by plain `docker compose`
cp .env.example .env.dev    # used with --env-file .env.dev (development)
cp .env.example .env.prod   # used with --env-file .env.prod (production)
```

Fill `.env.dev` for local work and `.env.prod` for production, then always pass the matching file explicitly with `--env-file` — see [Step 2](#step-2-configure-environment-variables) and [Section 3](#3-starting-infrastructure-services).

- **Development:** `docker compose --env-file .env.dev -f docker-compose.dev.yml up -d`
- **Production:** [the ordered four-step flow](#2-production) below.
- **Full documentation:** [`docs/README.md`](docs/README.md) — tech stack, architecture, expected results, MLOps, deployment and runbooks.

---

## 1. System Prerequisites

Before running the project, verify that your host system meets the following requirements:

### Operating System:
- **Linux** (Ubuntu 22.04/24.04, Debian 12, Fedora, or equivalent recommended).
- **macOS** (13+ Ventura or Sonoma with Docker Desktop).
- **Windows** (via WSL2 with Ubuntu).

### Required Software:
1. **Python 3.12+** (tested on Python 3.12.3).
2. **`uv` (0.12.20+)** — Ultra-fast Rust-based Python package and workspace manager:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. **Docker Engine (24.0+) & Docker Compose (v2.20+)** — For running Kafka KRaft brokers, PostgreSQL 16, Elasticsearch, Fluent Bit, and Grafana.
4. **OpenSSL** — For generating secure hexadecimal passwords.
5. **Git** — For repository cloning and version control.

---

## 2. Installation & Environment Configuration

### Step 1: Clone the Repository & Install Dependencies
Clone the repository and synchronize the isolated virtual environment using `uv`:

```bash
git clone https://github.com/your-org/<repo_name>.git
cd <repo_name>

# Install all runtime and developer dependencies using uv
uv sync
```

### Step 2: Configure Environment Variables

Create one environment file per mode from the provided template, then edit them:

```bash
cp .env.example .env        # fallback for plain `docker compose`
cp .env.example .env.dev    # passed with --env-file .env.dev in development
cp .env.example .env.prod   # passed with --env-file .env.prod in production
```

> [!IMPORTANT]
> Always invoke Compose with the matching `--env-file`: `.env.dev` in development, `.env.prod` in production. Plain `docker compose` without `--env-file` falls back to `.env`. These files are git-ignored — never commit credentials.

**Minimum values to fill in `.env.dev`:**

| Variable | Value for local development |
| :--- | :--- |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:29094,localhost:29095,localhost:29096` (local 3-broker KRaft cluster) |
| `ENVIRONMENT` | `dev` (relaxed JWE/Vault defaults, debug logs, dry-run action-taker) |
| `GUARDIAN_DATABASE_URL` | local PostgreSQL connection string |
| `GF_SECURITY_ADMIN_PASSWORD` | a generated local secret |
| `INFLUXDB_ORG` / `INFLUXDB_BUCKET` | optional — defaults are `guardian` / `telemetry` |

**Minimum values to fill in `.env.prod`:**

| Variable | Value for production |
| :--- | :--- |
| `KAFKA_BOOTSTRAP` | broker list of the externally deployed OpenStack cluster — **required**; the prod stack does not start local brokers |
| `ENVIRONMENT` | `prod` (strict JWE encryption/decryption, Vault TLS verification, live action-taker) |
| `VAULT_ADDR` / `VAULT_NAMESPACE` | Vault server; `admin` for HCP Vault |
| `VAULT_SKIP_VERIFY` | `false` |
| `JWE_DECRYPT` / `JWE_ENCRYPT_OUTPUT` | `true` |
| `OPENSEARCH_HOST` / `OPENSEARCH_PORT` / `OPENSEARCH_USER` | Aiven OpenSearch endpoint and user |
| `OPENSEARCH_GRAFANA_USER` | OpenSearch reader for Grafana |
| `POSTGRES_GRAFANA_HOST` / `PORT` / `USER` / `DB` | Supabase session pooler |
| `GF_SECURITY_ADMIN_PASSWORD` | generated admin secret |
| `INFLUXDB_ORG` / `INFLUXDB_BUCKET` | InfluxDB destination (must match the token secret file) |

Key environment variables used in either file:

| Variable | Purpose | Default / Example |
| :--- | :--- | :--- |
| `POSTGRES_USER` | PostgreSQL superuser username | `guardian` |
| `POSTGRES_DB` | PostgreSQL runtime database name | `guardian` |
| `GUARDIAN_DATABASE_URL` | Application database connection string | `postgresql://guardian:...@localhost:5432/guardian` |
| `ELASTIC_PASSWORD` | Password for Elasticsearch `elastic` admin account | *Generated hex secret* |
| `ELASTICSEARCH_PASSWORD` | Password for Python asynchronous logging client | *Same as ELASTIC_PASSWORD* |
| `GUARDIAN_ELASTICSEARCH_URL`| Endpoint for Elasticsearch audit logging | `http://localhost:9200` |
| `OPENSEARCH_HOST` / `OPENSEARCH_PORT` / `OPENSEARCH_USER` | Aiven OpenSearch endpoint and user that Fluent Bit ships container logs to | *From the Aiven console* |
| `OPENSEARCH_GRAFANA_USER` | OpenSearch read user for Grafana (`grafana_reader` locally) | `grafana_reader` |
| `POSTGRES_GRAFANA_HOST` / `PORT` / `USER` / `DB` | Supabase session pooler for Grafana Postgres panels | *Mentor / Supabase console* |
| `GF_SECURITY_ADMIN_PASSWORD` | Admin password for Grafana web dashboard | *Generated admin secret* |
| `KAFKA_BOOTSTRAP_SERVERS` | Kafka cluster broker bootstrap addresses | `localhost:29094,localhost:29095,localhost:29096` |

### Step 3: Generate Required Secret Files
Security policies mandate that passwords for PostgreSQL, Kafka, and Grafana are mounted strictly through Docker secrets under the `secrets/` directory (never committed to Git).

Run the following script to generate all required secret files with 32-byte hexadecimal passwords:

```bash
mkdir -p secrets

for secret in \
  postgres_password.txt \
  postgres_grafana_password.txt \
  elastic_grafana_password.txt \
  opensearch_grafana_password.txt \
  kafka_broker_password.txt \
  kafka_admin_password.txt \
  kafka_client_password.txt \
  kafka_twin_password.txt \
  kafka_brain_password.txt \
  kafka_broadcast_password.txt \
  kafka_action_taker_password.txt; do
  if [ ! -f "secrets/$secret" ]; then
    openssl rand -hex 32 > "secrets/$secret"
    chmod 600 "secrets/$secret"
  fi
done
```

Fluent Bit / Grafana also need two files that the script above does not create, because their content comes from Aiven. `secrets/opensearch_fluentbit.conf` holds one line, `@SET OPENSEARCH_PASSWORD=<password>`, and `secrets/opensearch_ca.pem` is the Aiven project CA certificate used to verify the TLS connection. Put the Supabase `reader` password in `secrets/postgres_grafana_password.txt` and the OpenSearch Grafana reader password in `secrets/opensearch_grafana_password.txt`.

> [!IMPORTANT]
> The `secrets/` directory is excluded by `.gitignore`. Never commit plaintext credentials to Git. If a PostgreSQL data volume already exists, updating `secrets/postgres_password.txt` will not retroactively change the database credentials unless the volume is deleted or altered manually in PostgreSQL.

### Step 4: Configure HashiCorp Vault Agent Sidecar (Flink Key Sync)
To enable live Vault key fetching and automatic key rotation for Flink (`jobmanager` and `taskmanager`s), configure Vault Agent AppRole credentials:

```bash
mkdir -p vault/secrets
printf '%s' "<approle-role-id>" > vault/secrets/role_id
printf '%s' "<approle-secret-id>" > vault/secrets/secret_id
chmod 600 vault/secrets/role_id vault/secrets/secret_id
```

Then set `VAULT_ADDR` (and `VAULT_NAMESPACE=admin` if using HCP Vault, plus `ENVIRONMENT=prod` to activate optional JWE decryption and signature checks) in the matching environment file — `.env.prod` for production, `.env.dev` for development. Optionally set `GUARDIAN_ROTATION_URL` or `ROTATION_WEBHOOK_URL` so `vault-agent` triggers a non-blocking fire-and-forget HTTP `POST` (`{"rotation": true, ...}`) whenever any watched secret rotates. The `vault-agent` sidecar in `compose/services/compose.processing.yml` authenticates via AppRole, polls KV v2 secrets every `30s` using [`infra/vault/agent/agent.hcl`](infra/vault/agent/agent.hcl), and writes Guardian's four directional key paths into the shared `vault_keys` volume mounted read-only at `/vault/secrets` inside Flink containers:
- **Decrypt inbound JWE with Guardian's private keys (active only when `ENVIRONMENT=prod` and `JWE_DECRYPT=true`):** `comm/guardian/twin/private` and `comm/guardian/brain/private`
- **Encrypt outbound JWE with peer public keys (via `EncryptJwe` / `Orchestrator.encrypt_for_peer`):** `comm/twin/guardian/public` and `comm/brain/guardian/public`

---

## 3. Starting Infrastructure Services (Docker Compose)

All Dockerfiles live under `container/`, and the backend infrastructure is organized into modular Compose definitions under `compose/services/` (`compose.broker.yml`, `compose.processing.yml`, `compose.monitoring.yml`, `compose.mlops.yml`, `compose.airflow.yml`, `compose.mock-twin.yml`) with environment overlays under `compose/env/`. The Flink stack submits `sensor-validation-pipeline`, `static-check-pipeline`, `model-inference-pipeline`, and `guardian-processor-raw-ingestor`. The latter consumes `telemetry-validated` with the `raw-ingestor` group and writes schema-valid `Sensor` points to InfluxDB.

Create these local Docker secret files before starting the monitoring and processing stacks: `secrets/influxdb_username.txt`, `secrets/influxdb_password.txt`, and `secrets/influxdb_token.txt`. Use the same token for InfluxDB initialization and the Flink sink; the credential files are ignored by Git. Set `INFLUXDB_ORG` and `INFLUXDB_BUCKET` in `.env` only if you want to override the `guardian` and `telemetry` defaults. InfluxDB is available at `http://localhost:8086`.

### Start the Full Stack

Create the shared network once, before starting any stack:

```bash
docker network inspect shared-backend >/dev/null 2>&1 || docker network create shared-backend
```

Every command below passes the matching environment file explicitly with `--env-file`.

#### 1. Development

Includes `mock-twin`, local Kafka brokers, relaxed JWE/Vault defaults, debug logs, dry-run action-taker and source bind mounts:

```bash
docker compose --env-file .env.dev -f docker-compose.dev.yml up -d
```

#### 2. Production

Connects to the externally deployed Kafka broker via `KAFKA_BOOTSTRAP` from `.env.prod`, enforces `ENVIRONMENT=prod`, JWE encryption/decryption, Vault TLS verification, live action-taker, baked images and `restart: always`. Start it in four ordered steps so the mock Twin's Vault Agent and mTLS MCP server are ready before the Guardian processing stack:

```bash
# 0. Ensure external Docker network exists
docker network inspect shared-backend >/dev/null 2>&1 || docker network create shared-backend

# 1. Start mock-twin Vault Agent + mTLS MCP server first
docker compose --env-file .env.prod -f compose/services/compose.mock-twin.yml up -d twin-vault-agent mock-twin-mcp

# 2. Start prod monitoring (OpenSearch + Grafana + InfluxDB, no Elasticsearch) and Triton
docker compose --env-file .env.prod -f compose/services/compose.monitoring.yml -f compose/env/monitoring.prod.yml up -d
docker compose --env-file .env.prod -f compose/services/compose.triton-production.yml -f compose/env/triton-production.prod.yml up -d

# 3. Start prod processing with the temporary mock-twin mTLS overlay
docker compose --env-file .env.prod \
  -f compose/services/compose.processing.yml \
  -f compose/env/processing.prod.yml \
  -f compose/env/processing.prod-mock-twin.yml up -d

# 4. Run mock-twin telemetry producer (JWE-encrypted + Ed25519-signed -> OpenStack Kafka)
docker compose --env-file .env.prod -f compose/services/compose.mock-twin.yml up kafka-healthcheck mock-twin
```

> [!NOTE]
> Step 4 intentionally uses `up` rather than `up -d` so the healthcheck and producer stay in the foreground and you can watch telemetry being sent. You can omit `kafka-healthcheck` if broker reachability is already confirmed.

#### 3. Base stack (environment-neutral defaults)

```bash
docker compose up -d
```

### Or Start Subsystems Individually:

Prefix each command below with the matching `--env-file` (`.env.dev` or `.env.prod`), for example `docker compose --env-file .env.dev -f compose/services/compose.processing.yml up -d`.

- **Stream Processing (Vault Agent, Apache Flink, Producer, Action Taker):**
  ```bash
  docker compose -f compose/services/compose.processing.yml up -d
  ```
- **3-Broker Kafka Cluster (KRaft Mode):**
  ```bash
  docker compose -f compose/services/compose.broker.yml up -d
  ```
- **Observability Stack (Postgres, InfluxDB, OpenSearch + Fluent Bit, Grafana; local Elasticsearch optional for dual-ship):**
  ```bash
  docker compose -f compose/services/compose.monitoring.yml up -d
  ```

### Verify Service Status:

Use the same `--env-file` you started with:

```bash
docker compose --env-file .env.dev -f docker-compose.dev.yml ps
# production example
docker compose --env-file .env.prod -f compose/services/compose.processing.yml ps
```

### Inspect Kafka Topic Provisioning:
```bash
docker compose logs kafka-init
```

> [!NOTE]
> `kafka-init` only exists in the local development broker stack. In production the OpenStack brokers are provisioned separately — see [`docs/RUN_DEPLOYMENT.md`](docs/RUN_DEPLOYMENT.md).

The `kafka-init` container automatically provisions the broker topics and configures role-based access control (RBAC):

| Topic | Partitions | Replication | Primary Purpose & Access |
| :--- | :---: | :---: | :--- |
| `telemetry-ingest` | 6 | 3 | Raw incoming stream from Twin (`User:twin` write, `User:guardian` read; groups `guardian-processor-*`) |
| `telemetry-validated` | 6 | 3 | Clean stream consumed by Guardian, City Brain, and InfluxDB (`User:guardian` read; groups `guardian-processor-*` and `raw-ingestor`) |
| `telemetry-confirmation`| 6 | 3 | Ed25519-signed trust verdicts (`User:guardian` write, `User:brain`/`User:twin` read) |
| `telemetry-anomaly` | 3 | 3 | Anomaly events consumed by ActionTaker (`User:action_taker` read) |
| `telemetry-dlq` | 3 | 3 | Dead-letter queue for rejected/corrupt payloads |
| `devices-metadata` | 3 (compacted) | 3 | Topology and physical range bounds |

---

## 4. Running the Guardian Orchestrator

The **Guardian Orchestrator** connects message brokers, sliding ring buffers, DSP feature pipelines, and machine learning models:

```bash
uv run python -m guardian_layer.orchestrator
```

> [!NOTE]
> This single-process entrypoint is no longer present in source. The runtime is four PyFlink jobs plus the Action Taker — see [`docs/architecture/flink-jobs.md`](docs/architecture/flink-jobs.md) and [`docs/overview/data-flow.md`](docs/overview/data-flow.md). The KPIs in Section 6 are historical baselines; current measurements are in [`docs/research/expected-results.md`](docs/research/expected-results.md).

### Orchestrator Pipeline Flow:
1. **Stream Ingestion & Buffering:** Consumes validated readings into sliding memory buffers ($2.75\,\mu\text{s}$ ingestion latency).
2. **Deterministic Static Filtering:** Catches out-of-range readings, dropout silence ($>60\text{ s}$), and spatial $k$-NN cluster spoofing.
3. **Discrete Wavelet Transforms (DWT):** Computes multi-level Haar wavelet energy subbands ($d_1, d_2, d_3$), robust $Z$-scores, and difference kurtosis.
4. **Machine Learning Inference:** Evaluates short-window ($20\text{ s}$) XGBoost models (`AnomalyDetector`) and long-window ($24\text{ h}$) historical models (`LongAnomalyDetector`).
5. **Relational Storage:** Persists raw readings, transformed feature windows (JSONB), and model outputs with model version attribution (`model_version`).
6. **Zero-Trust Dispatch:** Publishes Ed25519-signed cryptographic verdicts to `telemetry-confirmation` and dispatches detected anomalies to `telemetry-anomaly`.
7. **Rate-Limited Logging:** Batches operational logging metrics every 30 seconds to prevent console and I/O saturation.

---

## 5. Running the Cross-Layer Integration Scenarios

The integration harness (`mocks/run_scenarios.py`) connects **Layer 1 (Digital Twin)**, **Layer 3 (Guardian Layer)**, and **Layer 2 (City Brain)** in a closed-loop zero-trust verification suite:

```bash
uv run python mocks/run_scenarios.py
```

> [!NOTE]
> `mocks/run_scenarios.py` is not present in the current source. The executable scenarios are defined in `mocks/scenarios/scenario_definitions.py` (six scenarios); see [`docs/testing/integration-scenarios.md`](docs/testing/integration-scenarios.md). Scenarios 7–8 below are retained from the testbook/scenario-matrix documentation.

### Verified Scenarios:
- **Scenario 1 [BASELINE]:** Nominal Stream Operation $\rightarrow$ Guardian signs `TRUSTED` $\rightarrow$ Brain executes municipal optimizations (`set_valve(optimal_flow)`).
- **Scenario 2 [STATIC_CHECK]:** Physical Range Breach ($15.5\text{m} > 12.0\text{m}$) $\rightarrow$ Device quarantined $\rightarrow$ Brain executes flood valve relief.
- **Scenario 3 [STATIC_CHECK]:** Sensor Silence ($>60\text{ s}$) $\rightarrow$ Device quarantined $\rightarrow$ Brain dispatches maintenance crew.
- **Scenario 4 [SPATIAL_CHECK]:** Spatial Cluster Spoofing $\rightarrow$ Device isolated $\rightarrow$ Brain confirms security containment.
- **Scenario 5 [AI_INFERENCE]:** Hardware Jitter Burst $\rightarrow$ XGBoost classifies `SENSOR_MALFUNCTION` ($0.991$) $\rightarrow$ Technician dispatched.
- **Scenario 6 [AI_INFERENCE]:** Synthetic Bitstream Inversion $\rightarrow$ XGBoost classifies `NOT_SENSOR_DATA` ($1.000$) $\rightarrow$ Device isolated.
- **Scenario 7 [AI_LONG_WINDOW]:** 24-hour Database Lookback $\rightarrow$ Historical Haar grid evaluated $\rightarrow$ ModelOutput logged with `model_version="long_window_24h"`.
- **Scenario 8 [SECURITY_GATE]:** Anti-Corruption ACL Gate $\rightarrow$ Telemetry from quarantined/isolated devices dropped at boundary.

---

## 6. Running Performance & Latency Benchmarks

The benchmark suite measures microsecond ingestion speed and complete end-to-end pipeline latency under production-equivalent database and ML load:

```bash
uv run python scripts/benchmark_orchestrator.py
```

### 5,000-Message Burst Benchmark (Before vs After)

Measured with `TWIN_MESSAGE_COUNT=5000` and `TWIN_RATE=0`. **Before** = two 20 s tumbling
windows; **After** = Option 1 + Option 2.

| Stage | Before | After | Speedup |
| :--- | :--- | :--- | :--- |
| `mock-twin` publish | 0.24 s | 0.27 s | — |
| Postgres `public.transformed_windows` insert | 28.29 s | 4.02 s | **7.0× faster** |
| `telemetry-dlq` (`TRITON_UNREACHABLE`, incl. 7 s retry backoff) | 35.89 s | 11.25 s | **3.2× faster** |
| Estimated end-to-end when Triton is up (~10 ms inference) | ~28.3 s | ~4.3 s | **~6.6× faster** |
| Window span preserved in DB (`window_end - window_start`) | 00:00:20 | 00:00:20 | Identical |

Full detail: [`docs/testing/benchmarks.md`](docs/testing/benchmarks.md).

### Measured Key Performance Indicators (KPIs):
- **Ingestion Throughput (legacy orchestrator):** **40,941 readings/sec** ($24.43\,\mu\text{s}$ per reading).
- **Sliding Ring Buffer Flush Latency:** **$15.55\,\mu\text{s}$**.
- **100-Reading Batch Latency:**
  - **Mean:** **$52.87\text{ ms}$** ($\pm 4.12\text{ ms}$)
  - **P50 (Median):** **$51.20\text{ ms}$**
  - **P95:** **$64.50\text{ ms}$**
  - **P99:** **$68.99\text{ ms}$**
- **Pipeline Processing Rate:** **~1,891 readings/second** with live dual-table PostgreSQL 16 persistence ($528\,\mu\text{s}$ effective per-reading cost).
- **Latency Headroom:** Achieves $>54\%$ CPU margin under sustained peak load relative to the $150\text{ ms}$ real-time budget.

---

## 7. Automated Testing, Linting & Code Quality

### Run Complete Test Suite:
```bash
uv run pytest
```

### Run Infrastructure Verification Tests:
```bash
uv run pytest tests/infra/test_compose.py -v
```

### Run Fast Code Linting (`ruff`):
```bash
uv run ruff check .
```

### Format Codebase (`ruff`):
```bash
uv run ruff format .
```

---

## 8. Web Dashboards & Observability

| Service | Local URL | Default Credentials / Secret Reference | Description |
| :--- | :--- | :--- | :--- |
| **Grafana Monitoring** | `http://localhost:3000` | User: `admin` / Password: `GF_SECURITY_ADMIN_PASSWORD` | Live monitoring of sensor health, model scores, and logs |
| **Apache Flink Dashboard** | `http://localhost:8081` | None (Local bind) | Stream processing topology, JobManager overview, TaskManager slot allocation, and checkpoints |
| **Kafka UI** | `http://localhost:8080` | User: `admin` / Password: `secrets/kafka_admin_password.txt` | Broker cluster health, topic partition inspector, ACL viewer |
| **PostgreSQL** | `localhost:5432` | User: `guardian` / Password: `secrets/postgres_password.txt` | Relational database (`raw_readings`, `model_outputs`) |
| **Elasticsearch** | `http://localhost:9200` | User: `elastic` / Password: `ELASTIC_PASSWORD` | Distributed JSON log analytics index (`guardian-logs`) |

---

## 9. Standards Compliance & Security Guidelines

- **ISO/IEC 42001:2023 (Artificial Intelligence Management System):** Strict adherence to data provenance, scale-free wavelet normalization, model lineage tracking (`model_version`), and an ultra-low false-alarm budget ($<0.04$ FA/sensor-day, achieved $0.008$).
- **NIST SP 800-207 (Zero Trust Architecture):** The City Brain holds incoming telemetry in `WAITING_FOR_GUARDIAN_TRUST`, preventing unverified readings from triggering false city actuations.
- **NIST SP 800-57 & Ed25519 Cryptography:** Asymmetric signatures provide cryptographic non-repudiation on ingest streams and outgoing trust confirmation messages.
- **Least Privilege:** Microservices use dedicated SASL credentials with topic-scoped permissions. Internal database and broker ports are bound strictly to `127.0.0.1`.

---

## 10. Contributors & Acknowledgments

A sincere thank you to all the contributors whose hard work, collaboration, and expertise brought **Guardian Layer** to life and earned **First Place in the TSYP CS Challenge**. Thank you to every member of the team for your dedication across development, AI research, DevOps, security, and quality assurance.

| Contributor | Role |
| :--- | :--- |
| **Yassine Smaoui** | Dev |
| **Firas Lahiani** | Dev |
| **Maryem Bennani** | Research AI |
| **Edam Hakim** | AI Team |
| **Yessine Hakim** | AI Team |
| **Malek Manai** | AI Team |
| **Jlassi Imen** | DevOps |
| **Amina Balti** | Security (HashiCorp Vault configuration) |
| **Rania Kaabi** | Security (HashiCorp Vault configuration) |
| **Ritej Bejaoui** | QA |
| **Mariem Gzih** | QA |
| **Khalil Aloui** | QA |
| **Wala Oueslati** | Tester |

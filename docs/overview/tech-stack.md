# Tech stack

Versions below are taken from `pyproject.toml`, the `container/Dockerfile.*` files, the
`compose/services/*.yml` files and the existing setup documents. Where two versions exist (Flink,
Python) both are shown.

## Runtime and tooling

| Component | Version / image | Role |
|---|---|---|
| Python (host, `uv`) | ≥3.12 (tested 3.12.3), `uv` 0.12.20+ | Package/workspace manager; `uv sync`, `uv run` |
| Python (Flink image) | 3.11 (deadsnakes PPA) | Runtime inside `container/Dockerfile.flink` |
| Build backend | `uv-build` ≥0.12.20,<1 | `pyproject.toml` |
| Lint / format | `ruff` 0.16.9 | `E,W,F,I,B,UP`, line length 88 |
| Type checking | `basedpyright` 1.40.2, `mypy` 2.3.1 | `standard` mode, Python 3.12 |
| Tests | `pytest` 9.1.1 + asyncio, xdist, benchmark, timeout | `-n auto --dist loadscope` |
| Migrations | `alembic` 1.20.1, SQLAlchemy 2.0, psycopg 3.2 | Schema versioning under `migrations/` |

## Messaging and stream processing

| Component | Version / image | Role |
|---|---|---|
| Apache Kafka (local dev) | `apache/kafka:4.3.1` | 3-node KRaft cluster, SASL_SSL/PLAIN, RF=3, min ISR=2, lz4 |
| Apache Kafka (production) | `docker.io/apache/kafka:4.3.1` under Podman + systemd | 3–11 brokers on OpenStack Ubuntu 24.04 VMs |
| Kafka UI | `ghcr.io/kafbat/kafka-ui:latest` | Local `:8080`; separate OpenStack-targeting project |
| Apache Flink / PyFlink | base `flink:1.20.1-scala_2.12-java17`; image `sensor-flink:1.20` | Four streaming jobs; `container/Dockerfile.flink` |
| Flink Kafka connector | `flink-sql-connector-kafka-3.3.0-1.20.jar` | Kafka source/sink |
| CI PyFlink | `apache-flink==2.3.0` (`pyproject.toml`) | Tests and local imports; differs from the 1.20.1 image |
| Flink state | `hashmap`, checkpoints every 30 000 ms, exponential-delay restart | 3 TaskManagers × 8 slots = 24 slots |
| confluent-kafka | 2.16.1 | Action Taker consumer |

## AI and model serving

| Component | Version | Role |
|---|---|---|
| numpy | <2.2.0 | Array math |
| PyWavelets | ≥1.10.0 | `haar` / `db4` multi-level decomposition |
| XGBoost (CPU) | ≥3.4.1 | Multiclass anomaly classifiers; `model.json` format |
| polars | ≥2.2.0 | Windowed dataframes |
| pydantic / pydantic-settings | ≥2.13.5 / ≥2.15.0 | Domain models and YAML-backed settings |
| scikit-learn | ≥1.9.1 (dev/research/training) | Baselines, metrics |
| NVIDIA Triton Inference Server | `nvcr.io/nvidia/tritonserver:26.10-py3` | FIL backend, gRPC `:8001` |
| Triton model format | UBJ (`model.ubj`), FP32 `input__0[20]` → `output__0[3]`, `max_batch_size: 1024` | Served short/long-window models |

## Databases, storage and observability

| Component | Version / image | Role |
|---|---|---|
| PostgreSQL (local) | `postgres:16-alpine`, `127.0.0.1:5432` | Dev sink and Grafana source |
| Supabase Postgres | managed; session pooler `:5432` (15 conns), transaction pooler `:6543` | Production persistence, `mlflow` schema, RLS |
| Supabase Storage | buckets `datasets`, `mlflow-artifacts`, `triton-models`, `triton-backup` | Datasets, artifacts, deploy snapshots (50 MB/file limit) |
| InfluxDB | `influxdb:2.7-alpine`, org `guardian`, bucket `telemetry` | Raw telemetry, measurement `sensor_reading` |
| Elasticsearch (dev) | `docker.elastic.co/elasticsearch/elasticsearch:8.15.0` | Local `guardian-logs` index |
| OpenSearch | Aiven (prod); `opensearchproject/opensearch:3.10.0` (dev, `:9201`) | `logs-*` indices, ISM retention |
| Fluent Bit | `cr.fluentbit.io/fluent/fluent-bit:5.2.0` | Tails container logs, Lua enrich/redact, filesystem buffer |
| Grafana | `grafana/grafana:11.5.2` + OpenSearch datasource | 24-panel `guardian-monitoring` dashboard |

## Security

| Component | Version / mechanism | Role |
|---|---|---|
| HashiCorp Vault Agent | `hashicorp/vault:1.17`, AppRole, KV v2 (`max_versions=5`) | Render current + previous secrets every 30 s |
| Ed25519 | `cryptography` ≥50.0.2 | Sign inbound readings and outbound trust verdicts |
| JWE (RFC 7516) | RSA-OAEP(-256), ECDH-ES, X25519; A128/192/256GCM | Directional encryption of transport payloads in prod |
| mTLS | TLS ≥1.3, CA + client cert from Vault | Guardian ↔ Twin MCP server at `:8740/mcp` |
| Kafka ACLs | `StandardAuthorizer`, `KAFKA_ALLOW_EVERYONE_IF_NO_ACL_FOUND=false` | Topic-scoped SASL users |

## MLOps and orchestration

| Component | Version / image | Role |
|---|---|---|
| MLflow | `ghcr.io/mlflow/mlflow:v3.18.0`, image `guardian-mlflow:3.18.0`, `:5000` | Tracking + model registry, basic auth, artifact serving |
| Airflow | `apache/airflow:2.10.5-python3.12`, image `guardian-airflow:2.10.5`, `:8080` | `standalone`, `SequentialExecutor`, `@task.docker` DAGs |
| Training image | `ghcr.io/astral-sh/uv:0.8.15-python3.12-bookworm-slim`, image `guardian-training:local` | Training, comparison gate, export, deploy, webhook receiver |
| Webhook receiver | `uvicorn guardian_layer.mlops.webhook.app:app` on `:8090` | HMAC-SHA256 MLflow webhook → Airflow REST |

## Infrastructure as code

| Tool | Version / notes | Role |
|---|---|---|
| Terraform | ≥1.5.0; providers `openstack ~>3.0`, `tls ~>4.0`, `local ~>2.5` | OpenStack VMs, network, security groups |
| Ansible | `forks=10`, pipelining, `host_key_checking=False` | Broker bootstrap, HAProxy gateway, Tinyproxy |
| Podman + systemd | `kafka-broker.service` | Runs Kafka containers on broker VMs |
| HAProxy / Tinyproxy | L4 passthrough `29093+N → :9094`; egress proxy `:3128` | Broker access and package egress |

## Related

[Architecture](architecture.md) · [Getting started](../getting-started/local-setup.md) ·
[Configuration reference](../reference/configuration-reference.md)

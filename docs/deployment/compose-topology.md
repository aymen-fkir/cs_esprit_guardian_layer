# Compose topology

## Entrypoints

There is no root `docker-compose.yml`. The two root files glue together modular service files
and environment overlays using `include:`:

```text
docker-compose.dev.yml
  ├─ compose/services/compose.broker.yml     + (no overlay)
  ├─ compose/services/compose.processing.yml + compose/env/processing.dev.yml
  ├─ compose/services/compose.monitoring.yml + compose/env/monitoring.dev.yml
  ├─ compose/services/compose.triton-production.yml + compose/env/triton-production.dev.yml
  ├─ compose/services/compose.triton-staging.yml    (profiles, started manually)
  └─ compose/services/compose.mock-twin.yml
     (mlops + airflow includes are commented out; local OpenSearch is a separate project)

docker-compose.prod.yml
  ├─ compose/services/compose.processing.yml + compose/env/processing.prod.yml
  ├─ compose/services/compose.monitoring.yml + compose/env/monitoring.prod.yml
  ├─ compose/services/compose.triton-production.yml + compose/env/triton-production.prod.yml
  ├─ compose/services/compose.mlops.yml      + compose/env/mlops.prod.yml
  └─ compose/services/compose.airflow.yml    + compose/env/airflow.prod.yml
     (no broker, no mock-twin; KAFKA_BOOTSTRAP is required)
```

All stacks join the external network `shared-backend` (`docker network create shared-backend`).
The Compose *project* name inside each service file is its short name (`brokers`, `processing`,
`monitoring`, `triton-production`, `triton-staging`, `mlops`, `airflow`, `guardian-mock`, `opensearch-local`,
`guardian-deployment`).

## Services by stack

| Service file | Services |
|---|---|
| `compose.broker.yml` | `kafka-1`, `kafka-2`, `kafka-3`, `kafka-init`, `kafka-ui` |
| `compose.processing.yml` | `vault-agent`, `jobmanager`, `taskmanager`, `job-submitter`, `raw-ingestor-submitter`, `static-check-submitter`, `model-inference-submitter`, `action-taker` |
| `compose.monitoring.yml` | `postgres`, `grafana-postgres-init`, `grafana-elasticsearch-init`, `elasticsearch`, `influxdb`, `influxdb-dashboard-init`, `fluent-bit`, `grafana` |
| `compose.triton-production.yml` | `triton`, `triton-repository-init-production` |
| `compose.triton-staging.yml` | `triton-validate` (profile), `triton-staging` (profile), `triton-repository-init-staging` |
| `compose.mlops.yml` | `mlflow`, `mlflow-users-init`, `mlflow-webhook-receiver`, `mlflow-webhook-init` |
| `compose.airflow.yml` | `training-runner` (profile), `training-secrets-init`, `training-artifacts-init`, `airflow`, `airflow-users-init` |
| `compose.mock-twin.yml` | `twin-vault-agent`, `kafka-healthcheck`, `mock-twin`, `mock-twin-mcp` |
| `compose.opensearch-local.yml` | `opensearch` (`:9201`) |
| `compose.kafka-ui-openstack.yml` | `kafka-ui` pointed at OpenStack brokers |

## Volumes

`shared-backend` (network), `root_airflow_logs`, `airflow_home`, `airflow_training_secrets`,
`airflow_training_artifacts`, `vault_keys`, `twin_vault_keys`, `triton_repository`,
`triton_repository_staging`, `flink_checkpoints`, `flink_savepoints`, `postgres_data`,
`elasticsearch_data`, `influxdb_data`, `influxdb_config`, `grafana_data`,
`fluent_bit_state`, `kafka1_data`, `kafka2_data`, `kafka3_data`.

## Dev vs prod

| Aspect | Dev | Prod |
|---|---|---|
| JWE decrypt / encrypt | false | true |
| Vault | idle unless `ENVIRONMENT=prod` | strict TLS, `VAULT_SKIP_VERIFY=false` |
| Action Taker | `ACTION_TAKER_DRY_RUN=true` | live |
| Images | source bind mounts | baked images, `restart: always` |
| Brokers | local 3-node KRaft | external `KAFKA_BOOTSTRAP` |
| Elasticsearch | local + dual-ship | profile `local-elasticsearch`, Aiven OpenSearch only |
| MLOps / Airflow | includes commented out | included |

## Legacy names

Documents kept in the repository mention `docker-compose.mlops.yml`,
`docker-compose.airflow.yml`, `docker-compose.deployment.yaml`, `docker-compose.mock.yml` and a
root `docker-compose.yml`. Their current equivalents are the `compose/services/compose.*.yml`
files and `docker-compose.dev.yml` / `docker-compose.prod.yml`. The test fixture in
`tests/infra/conftest.py` merges the six service files when the root file is absent.

## Related

[Run modes](../getting-started/run-modes.md) · [Tech stack](../overview/tech-stack.md) ·
[Vault](vault.md) · [OpenStack deployment](../RUN_DEPLOYMENT.md)

# Run modes

## Choosing an entrypoint

| Command | Use when | Includes |
|---|---|---|
| `docker compose -f docker-compose.dev.yml up -d` | local development | broker, processing, monitoring, triton, mock-twin; relaxed JWE/Vault, debug logs, dry-run Action Taker, bind mounts |
| `KAFKA_BOOTSTRAP=<host:port,...> docker compose -f docker-compose.prod.yml up -d` | production | processing, monitoring, triton, mlops, airflow; strict JWE/Vault, live Action Taker, baked images, `restart: always` |
| `docker compose -f compose/services/compose.<stack>.yml up -d` | work on one subsystem | see table below |

There is no root `docker-compose.yml` in this checkout. Older documents that mention
`docker-compose.mlops.yml`, `docker-compose.airflow.yml`, `docker-compose.deployment.yaml` or
`docker-compose.mock.yml` refer to the current `compose/services/compose.*.yml` files and the two
root files above. See [Compose topology](../deployment/compose-topology.md).

## Subsystem stacks

| File | Services |
|---|---|
| `compose/services/compose.broker.yml` | `kafka-1/2/3`, `kafka-init`, `kafka-ui` |
| `compose/services/compose.processing.yml` | `vault-agent`, `jobmanager`, `taskmanager`, four `*-submitter` jobs, `action-taker` |
| `compose/services/compose.monitoring.yml` | `postgres`, InfluxDB, Elasticsearch, Fluent Bit, Grafana, init jobs |
| `compose/services/compose.triton-production.yml` | `triton`, `triton-repository-init-production` |
| `compose/services/compose.triton-staging.yml` | `triton-validate`, `triton-staging`, `triton-repository-init-staging` (profiles; manual) |
| `compose/services/compose.mlops.yml` | `mlflow`, `mlflow-users-init`, `mlflow-webhook-receiver`, `mlflow-webhook-init` |
| `compose/services/compose.airflow.yml` | `airflow`, training runners, secret/artifact init, users init |
| `compose/services/compose.mock-twin.yml` | `twin-vault-agent`, `kafka-healthcheck`, `mock-twin`, `mock-twin-mcp` |
| `compose/services/compose.opensearch-local.yml` | local OpenSearch (separate Compose project, `:9201`) |
| `compose/services/compose.kafka-ui-openstack.yml` | Kafka UI pointed at the OpenStack brokers |

Local OpenSearch is a separate project on purpose, so Fluent Bit does not ship its own logs into
the same index.

## Verifying a stack

```bash
docker compose ps
docker compose logs kafka-init
docker compose -f compose/services/compose.processing.yml logs jobmanager
```

## Python entrypoints used in development

| Purpose | Command |
|---|---|
| Run tests | `uv run pytest` |
| Compose verification tests | `uv run pytest tests/infra/test_compose.py -v` |
| Lint / format | `uv run ruff check .` / `uv run ruff format .` |
| Benchmarks | `uv run python scripts/benchmark_orchestrator.py` (legacy measurements; see [Benchmarks](../testing/benchmarks.md)) |

> [!NOTE]
> The root README still shows `uv run python -m guardian_layer.orchestrator` and
> `uv run python mocks/run_scenarios.py`. Neither entrypoint exists in the current source; the
> runtime is the four Flink jobs described in [Flink jobs](../architecture/flink-jobs.md) and the
> scenarios are defined in `mocks/scenarios/scenario_definitions.py`.

## Environment overlays

Each stack has matching overlays under `compose/env/`: `*.dev.yml` for development and
`*.prod.yml` for production (`processing.prod-mock-twin.yml` is a special production overlay using
the mock Twin). The overlays set topics, parallelism, feature flags and secret paths; see
[Configuration](configuration.md).

## Related

[Prerequisites](prerequisites.md) · [Local setup](local-setup.md) ·
[Deployment](../deployment/compose-topology.md)

# Code → docs map

Use this table when changing code: the right column tells you which page must be updated. The
existing AI map in [`docs/ai/README.md`](../ai/README.md) is kept for the AI subsystem.

| Source path | Document |
|---|---|
| `src/guardian_layer/consumer_producer/kafka_consumer/job.py` | [Sensor validation](../architecture/jobs/sensor-validation.md) |
| `.../static_check_job.py` | [Static check](../architecture/jobs/static-check.md) |
| `.../model_inference_job.py` | [Model inference](../architecture/jobs/model-inference.md) |
| `.../raw_ingestor_job.py` | [Raw ingestor](../architecture/jobs/raw-ingestor.md) |
| `.../shared/{kafka,confirmation,dlq,supabase_sink}.py` | [Data flow](../overview/data-flow.md), [Schemas](schemas.md), [Storage](../overview/storage.md) |
| `.../jobs/sensor_validation/auth/*`, `.../crypto/*`, `guardian_layer/utils/crypto/*` | [Security](../overview/security.md) |
| `.../action_taker/**` | [Action taker](../architecture/action-taker.md), [MCP tools](mcp-tools.md) |
| `guardian_layer/mcp_client/client.py` | [MCP tools](mcp-tools.md) |
| `guardian_layer/storage/{models,database}.py`, `storage/connections/postgress.py` | [Storage](../overview/storage.md) |
| `guardian_layer/models/*` | [Schemas](schemas.md) |
| `guardian_layer/utils/config.py`, `config/*.yaml` | [Configuration](../getting-started/configuration.md), [Configuration reference](configuration-reference.md) |
| `guardian_layer/pipelines/*`, `guardian_layer/ai/**` | [AI pipelines](../ai/pipelines.md), [AI inference](../ai/inference.md), [AI datasets](../ai/datasets.md) |
| `guardian_layer/opensearch/**`, `infra/fluent-bit/**` | [OpenSearch logging](../devops/opensearch-logging-quickref.md), [Observability](../architecture/observability.md) |
| `infra/kafka/kafka-init.sh` | [Kafka topics](kafka-topics.md) |
| `infra/vault/**` | [Vault](../deployment/vault.md), [Secrets and Vault](../getting-started/secrets-and-vault.md) |
| `infra/airflow/dags/*`, `infra/airflow/training/*` | [MLOps lifecycle](../mlops/overview.md), [Training DAGs](../mlops/training-dags.md) |
| `guardian_layer/mlops/**`, `triton_repository/**` | [Comparison gate](../mlops/comparison-gate.md), [Triton export](../triton-export.md), [Triton deploy](../triton-deploy.md) |
| `mocks/twin/**`, `mocks/brain/**`, `mocks/scenarios/scenario_definitions.py` | [Three-layer mocks](../architecture/three-layer-mocks.md), [Integration scenarios](../testing/integration-scenarios.md) |
| `compose/**`, `docker-compose.*.yml`, `container/Dockerfile.*` | [Compose topology](../deployment/compose-topology.md), [Tech stack](../overview/tech-stack.md) |
| `migrations/**`, `infra/supabase/**` | [Storage](../overview/storage.md), [Supabase database](../SupabaseDatabaseConfig.md) |
| `scripts/benchmark_orchestrator.py`, `research/**` | [Benchmarks](../testing/benchmarks.md), [Expected results](../research/expected-results.md), [Research index](../../research/README.md) |
| `tests/**` | [Test suite](../testing/test-suite.md) |

## Keeping links honest

After editing code or docs:

```bash
# list all relative links in docs and check targets exist
grep -rhoE '\]\([^)]+\.md[^)]*\)' docs | sed -E 's/^\]\(//; s/\).*//; s/#.*//' | sort -u
```

Resolve each path relative to the file that contains it. A broken link is treated the same as a
failing test in the review checklist of [Test suite](../testing/test-suite.md).

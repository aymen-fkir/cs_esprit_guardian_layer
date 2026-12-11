# Guardian Layer documentation

This is the full manual for the **Guardian Layer** — the zero-trust security perimeter of the
three-layer municipal IoT monitoring platform. The repository-root [`README.md`](../README.md)
is a short quickstart; this tree is the reference.

Nothing in this repository was deleted to build these pages. The older top-level documents are
kept for history and are listed in [Legacy documents](#legacy-documents) below; where a new page
supersedes one, the new page links back to it rather than replacing it.

## Reading paths by audience

| If you are a… | Start here | Then read |
|---|---|---|
| Researcher / paper author | [Project overview](overview/project.md) | [Research index](../research/README.md), [Expected results](research/expected-results.md), [AI docs](ai/README.md), [Benchmarks](testing/benchmarks.md) |
| Developer | [Getting started](getting-started/local-setup.md) | [Architecture](overview/architecture.md), [Data flow](overview/data-flow.md), [Reference](reference/code-to-docs.md) |
| Operator / DevOps | [Run modes](getting-started/run-modes.md) | [Compose topology](deployment/compose-topology.md), [Deployment](../docs/RUN_DEPLOYMENT.md), [Runbooks](operations/runbooks.md) |
| ML reviewer | [MLOps lifecycle](mlops/overview.md) | [Comparison gate](mlops/comparison-gate.md), [Triton export](triton-export.md), [Triton deploy](triton-deploy.md) |

## Documentation map

| Area | Pages |
|---|---|
| Overview | [Project](overview/project.md) · [Tech stack](overview/tech-stack.md) · [Architecture](overview/architecture.md) · [Data flow](overview/data-flow.md) · [Security](overview/security.md) · [Storage](overview/storage.md) · [Glossary](overview/glossary.md) |
| Getting started | [Prerequisites](getting-started/prerequisites.md) · [Local setup](getting-started/local-setup.md) · [Configuration](getting-started/configuration.md) · [Secrets & Vault](getting-started/secrets-and-vault.md) · [Run modes](getting-started/run-modes.md) |
| Runtime architecture | [Flink jobs](architecture/flink-jobs.md) · [Sensor validation](architecture/jobs/sensor-validation.md) · [Static check](architecture/jobs/static-check.md) · [Model inference](architecture/jobs/model-inference.md) · [Raw ingestor](architecture/jobs/raw-ingestor.md) · [Action taker](architecture/action-taker.md) · [Three-layer mocks](architecture/three-layer-mocks.md) · [Observability](architecture/observability.md) |
| AI / research | [AI overview](ai/README.md) · [Datasets](ai/datasets.md) · [Pipelines](ai/pipelines.md) · [Inference](ai/inference.md) · [Dataset builder](ai/dataset_builder.md) · [Expected results](research/expected-results.md) · [Research index](../research/README.md) |
| MLOps | [Lifecycle](mlops/overview.md) · [Training DAGs](mlops/training-dags.md) · [Comparison gate](mlops/comparison-gate.md) · [Webhooks](mlops/webhooks.md) · [Reconciliation](mlops/reconcile.md) |
| Deployment & data | [Compose topology](deployment/compose-topology.md) · [OpenStack deployment](RUN_DEPLOYMENT.md) · [Vault](deployment/vault.md) · [Dashboards](deployment/dashboards.md) · [Migrations](migration.md) · [Supabase database](SupabaseDatabaseConfig.md) · [Supabase storage](SupabaseBucketConfig.md) |
| Testing & operations | [Test suite](testing/test-suite.md) · [Integration scenarios](testing/integration-scenarios.md) · [Scenario / Action matrix](GUARDIAN_SCENARIO_MATRIX.md) · [Benchmarks](testing/benchmarks.md) · [Runbooks](operations/runbooks.md) · [OpenSearch logging](devops/opensearch-logging-quickref.md) |
| Reference | [Kafka topics](reference/kafka-topics.md) · [Configuration reference](reference/configuration-reference.md) · [MCP tools](reference/mcp-tools.md) · [Schemas](reference/schemas.md) · [Code → docs map](reference/code-to-docs.md) |

## Conventions

- Paths are relative to the repository root unless stated otherwise. Code under `src/guardian_layer/`
  is abbreviated as `guardian_layer/` where the context is clear.
- Issue tags such as `(#144)` are change IDs carried over from the original documents.
- Relative Markdown links with anchors are used throughout, e.g. `[StaticCheck](ai/pipelines.md#staticcheck)`.
- Every page that makes operational claims ends with links to deeper material; claims that come
  from research carry a "Caveats / Known limits" section.
- When code changes, update [the code → docs map](reference/code-to-docs.md) and re-run the link
  check described in [Test suite](testing/test-suite.md).

## Legacy documents

These files are retained unchanged for traceability. They are not deleted:

| Document | Status |
|---|---|
| [`RUN_DEPLOYMENT.md`](RUN_DEPLOYMENT.md) | Kept. Uses older Compose filenames; see [Compose topology](deployment/compose-topology.md) for the current entrypoints. |
| [`SupabaseDatabaseConfig.md`](SupabaseDatabaseConfig.md), [`SupabaseBucketConfig.md`](SupabaseBucketConfig.md) | Kept. Full RBAC/RLS detail; linked from the new overview pages. |
| [`mlflow-setup.md`](mlflow-setup.md), [`triton-export.md`](triton-export.md), [`triton-deploy.md`](triton-deploy.md) | Kept. Referenced from [MLOps lifecycle](mlops/overview.md). |
| [`model-inference-job.md`](model-inference-job.md), [`static-check-job.md`](static-check-job.md) | Kept. Referenced from the job pages under `architecture/jobs/`. |
| [`TRIPLET_TESTBOOK.md`](TRIPLET_TESTBOOK.md) and [`GUARDIAN_SCENARIO_MATRIX.md`](GUARDIAN_SCENARIO_MATRIX.md) | Kept. The current, code-aligned scenario set is in [Integration scenarios](testing/integration-scenarios.md). |
| [`migration.md`](migration.md) | Kept and linked from [Storage](overview/storage.md). |

# MLOps lifecycle

This page ties together the kept documents [`../mlflow-setup.md`](../mlflow-setup.md),
[`../triton-export.md`](../triton-export.md) and [`../triton-deploy.md`](../triton-deploy.md).
Nothing in those files was removed; the pages below add the orchestration and gate detail.

## End-to-end flow

```text
Airflow train_short_models (02:00 UTC) / train_long_models (03:00 UTC)
  │
  ├─ build_dataset        reuse committed artifact for the interval or build from Supabase S3
  ├─ require_dataset      skip on InsufficientDataError (no retries)
  ├─ train_and_publish    BaselineModel.fit → MLflow run → register as "unchecked" (user: airflow)
  └─ compare_gate         re-score production on the same dataset → "pending"
                          + candidate alias + reviewer email
  │
  ▼  reviewer sets approval_status=approved in the MLflow UI
  │
MLflow webhook (model_version_tag.set, HMAC-SHA256, 300 s replay window)
  → mlflow-webhook-receiver → Airflow REST
  → triton_export DAG: start triton-validate → export_model → parity check
                       → mark_deployable → trigger_deploy → stop triton
  → deploy_model DAG: snapshot → fetch → backup → stage → health check → aliases → deployed
  → reconcile_triton (hourly): Triton READY versions vs MLflow production alias
```

Any export/deploy failure rolls back volumes, Triton and aliases and emails the gate reviewers.

## Approval states

`guardian_layer/models/mlops.py::ApprovalStatus`:
`unchecked → pending → approved → deployable → deployed`, with `rejected` and `expired` branches.
`can_approve()` / `can_deploy()` enforce the transitions; `CandidateLifecycle` handles
`mark_deployable` and `mark_deployed`.

## Components

| Component | Role | Detail |
|---|---|---|
| MLflow 3.18.0 | tracking + registry, basic auth, artifact serving | [setup](../mlflow-setup.md) |
| Airflow 2.10.5 | DAG orchestration with `@task.docker` | [training DAGs](training-dags.md) |
| `guardian-training:local` | training, gate, export, deploy, webhook image | [comparison gate](comparison-gate.md) |
| MLflow webhook receiver | HMAC-signed tag events → Airflow REST | [webhooks](webhooks.md) |
| Triton 26.10-py3 | validation, production and staging instances | [export](../triton-export.md), [deploy](../triton-deploy.md) |
| `reconcile_triton` | hourly drift detection | [reconciliation](reconcile.md) |
| Supabase | Postgres (`mlflow` schema) + S3 buckets | [database](../SupabaseDatabaseConfig.md), [storage](../SupabaseBucketConfig.md) |

## Config block index

Settings for this lifecycle live in `config/settings.yaml` under `mlflow`,
`comparison_gate`, `triton_export`, `triton_deploy`, `mlflow_webhook`, `dataset_builder` and
`training_orchestration`. Defaults are listed in
[Configuration reference](../reference/configuration-reference.md).

## Related

[Training DAGs](training-dags.md) · [Comparison gate](comparison-gate.md) ·
[Webhooks](webhooks.md) · [Reconciliation](reconcile.md) ·
[Expected results](../research/expected-results.md)

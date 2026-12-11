# Triton reconciliation

**DAG:** `infra/airflow/dags/reconcile_triton.py` · **Schedule:** hourly ·
**Timeout:** 10 minutes · **Function:** `guardian_layer.mlops.reconcile_production()`.

## Purpose

Detect drift between what Triton actually serves and what MLflow marks as `production`. This is
the final safety net after [Triton deploy](../triton-deploy.md).

## Check

1. Query Triton for versions currently `READY` in each production model repository.
2. Query MLflow for the version carrying the `production` alias.
3. Compare:

| Condition | Result |
|---|---|
| Exactly one Triton version READY and it matches the MLflow production alias | pass |
| No READY version | fail + email |
| Multiple READY versions | fail + email (ambiguous state) |
| Triton unreachable | fail + email |

## Environments

Reconciliation covers the production environment (Triton service `triton`, volume
`triton_repository`, models `short_window` and `long_window_24h`). Staging is managed by the
deploy DAG with its own volume and `staging_` prefixed models.

## Tests

`tests/airflow/test_reconcile_triton_dag.py` parses the DAG with Airflow stubbed and verifies the
task wiring.

## Related

[MLOps lifecycle](overview.md) · [Triton deploy](../triton-deploy.md) ·
[Runbooks](../operations/runbooks.md)

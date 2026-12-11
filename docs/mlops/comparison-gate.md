# Comparison gate

Implemented in `guardian_layer/mlops/` (gate, storage, pipeline and utils) and driven from the
`compare_gate` task of [Training DAGs](training-dags.md).

## Purpose

A newly trained model is never promoted directly. It is re-scored against the **current
production model on the same dataset**, then a human reviewer approves it in the MLflow UI.

## Thresholds

From `comparison_gate` in `config/settings.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `max_f1_drop` | 0.01 | candidate F1 may not fall more than 0.01 below production |
| `max_fpr_rise` | 0.01 | false-positive rate may not rise more than 0.01 |
| `max_size_ratio` | 1.2 | candidate size may not exceed production by >20% |
| first model | F1 ≥ 0.5, FPR ≤ 0.1, size ≤ 50 MB | applied when no production model exists |
| `candidate_max_age_hours` | 48 | after this the candidate is `expired` |
| `rescore_attempts` | 3 | retries for rescoring |

## State machine

`unchecked → pending → approved → deployable → deployed`, with `rejected` and `expired` branches.
`can_approve()` and `can_deploy()` enforce transitions; `CandidateLifecycle.mark_deployable()` and
`mark_deployed()` are called by the export and deploy DAGs.

`infra/airflow/dags/expire_candidates.py` runs hourly and calls `expire_stale_candidates()`.

## Aliases

MLflow registry aliases `candidate` and `production` are used to address the models in the gate
and in Triton reconciliation. The reviewer approves by setting the version's `approval_status`
tag in the MLflow UI.

> [!WARNING]
> Two open points carried over from [`../mlflow-setup.md`](../mlflow-setup.md): S3 access keys
> bypass RLS, and the `airflow` user can still set `approval_status=approved` on its own candidate
> versions. Both are known limitations, not fixed behaviour.

## Tests

`tests/mlops/gate/`, `tests/mlops/storage/`, `tests/mlops/pipeline/`, `tests/mlops/utils/` cover
the gate rules and state transitions; `tests/airflow/test_expire_candidates_dag.py` covers the
expiry DAG.

## Related

[MLOps lifecycle](overview.md) · [Triton export](../triton-export.md) ·
[Webhooks](webhooks.md)

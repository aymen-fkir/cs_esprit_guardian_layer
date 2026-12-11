# Training DAGs

Defined in `infra/airflow/dags/training_notebooks.py`; training code is in
`infra/airflow/training/short_window_training.py` and `long_window_training.py`.

## DAGs

| DAG | Schedule | Model | Experiment |
|---|---|---|---|
| `train_short_models` | `0 2 * * *` | `short_window` | `guardian-training-short` |
| `train_long_models` | `0 3 * * *` | `long_window_24h` | `guardian-training-long` |

Each DAG is a mapped `TaskGroup` per model (one task group per registered model name) and runs
inside the `guardian-training:local` image via `@task.docker`. `max_active_runs=1`,
`execution_timeout=2 h` per Docker task, retries 3 with 60 s exponential backoff. Settings come
from `training_orchestration` in `config/settings.yaml` with `GUARDIAN_TRAINING_*` overrides.

## Task chain

| Task | Function | Behaviour |
|---|---|---|
| `build_dataset` | `run_dataset_build` | builds from the latest S3 dataset or reuses the committed artifact for the interval |
| `require_dataset` | — | skips downstream work on `InsufficientDataError`, **no retries** |
| `train_and_publish` | `run_train_and_publish` | `BaselineModel.fit` (seed 0, `{"n_jobs":1,"eval_metric":"mlogloss"}`), threshold selected to maximise macro-F1 on validation, plots logged, registered as `unchecked` by the `airflow` user |
| `compare_gate` | `run_compare_gate` → `run_gate` | re-scores production on the same dataset; `rejected` is a valid result, not a task failure |

## Dataset acquisition

`guardian_layer/training/datasets/`:

| Module | Role |
|---|---|
| `config.py` | `S3Settings`; endpoint/region from env or `.env`, keys from `secrets/s3_access_key.txt` / `s3_secret_key.txt` |
| `client.py` | `S3Client` protocol, `create_s3_client()` via boto3 |
| `selection.py` | bucket `datasets`, `pick_latest(client, horizon)` selects max `(LastModified, Key)` under `short/` or `long/` |
| `cache.py` | cache root `$GUARDIAN_TRAINING_DATASET_CACHE` or `~/.cache/guardian_layer/datasets`; temp download with size verification |
| `download.py` | `download_latest_dataset(root, horizon)`, `download_dataset_uri(root, uri)` for arbitrary `s3://bucket/key` (#146) |

## Validation before training

Both training modules validate the Parquet schema, split names and chronology before fitting.
Logged metrics: accuracy, macro/weighted precision, recall and F1, `fpr`, `roc_auc_ovr_macro`,
plus plots `confusion_matrix.png`, `roc_curve_ovr.png`, `pr_curve_ovr.png`.

## Failure alerts

`send_failure_alert()` emails `[Guardian] <dag>.<task> failed` with the Airflow log URL and a hint
to search `logs-airflow-*` in OpenSearch. Alerts are implemented in `training_alerts.py` and
tested in `tests/airflow/test_training_alerts.py`.

## Related

[MLOps lifecycle](overview.md) · [Comparison gate](comparison-gate.md) ·
[AI inference](../ai/inference.md) · [Dataset builder](../ai/dataset_builder.md)

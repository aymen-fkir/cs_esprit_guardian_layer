# Triton export of a registered model (#144)

The exporter turns one registered MLflow model version into the folder Triton's FIL backend serves. It then checks a running Triton predicts what the MLflow model predicts, and stores the result on the version's run. #145 deploys only versions this step tagged `validated`.

Trigger the `triton_export` DAG in Airflow (see "From Airflow (automatic)"): it starts the validation Triton, runs the export and stops Triton again. There is no command line. The entry point is one function:

```python
from guardian_layer.mlops.triton import export_to_triton

result = export_to_triton("short_window", "3")  # a TritonExport
```

It logs in to MLflow as the `airflow` user, like the training runner: it needs `MLFLOW_TRACKING_URI`, and reads the password from `MLFLOW_TRACKING_PASSWORD` or else `secrets/mlflow_airflow_password.txt`. It opens one HTTP client to the validation Triton and closes it when the export ends, passed or failed.

## Code layout

`src/guardian_layer/mlops/triton/`, laid out like `ai/dataset_builder/`:

| Path | Role |
|---|---|
| `export.py` | `export_to_triton`, `build_dependencies` (wires every step from the settings), `export_payload` (the result as plain data for Airflow) |
| `factory.py` | `ExporterFactory` (exporters by name) |
| `interface/` | `Exporter`, the abstract class the registry holds |
| `exporters/fil.py` | `FilExporter`, registered as `fil`: the steps below |
| `client.py` | `TritonClient` (tenacity retries) and its `triton_client(...)` context manager |
| `pipeline/` | One file per step: source, sample, repository, model config, compare, expected results, formats |
| `storage/publish.py` | Uploads the folder and sets the tags |
| `schema.py`, `exceptions.py` | The dataclasses and the errors |

The model itself is loaded by the shared `src/guardian_layer/mlops/model_loading/` package (`LoaderFactory`, `ModelLoader`, `loaders/xgboost.py`, `load_model`), which the comparison gate (#142) also uses to rescore the production model. The source then checks that Triton can serve the model's format (`pipeline/formats.py`), so a format with no Triton mapping still fails before any sampling.

### Add a model library

Write one loader under `mlops/model_loading/loaders/`, register it under its MLflow flavor name, and import its module in that folder's `__init__.py`:

```python
@LoaderFactory.register("lightgbm")
class LightGBMLoader(ModelLoader):
    def load(self, model_dir: Path, flavor: Mapping[str, Any]) -> LoadedModel:
        # return the model file, its sizes and a predict_proba callable
        ...
```

The source picks the first flavor in the version's `MLmodel` file that has a loader. Only `xgboost` is registered today. A new library also needs a Triton format in `pipeline/formats.py` and a backend that can serve it.

### Add an exporter

Subclass `Exporter` under `exporters/`, register it with `@ExporterFactory.register("<name>")`, import it in `exporters/__init__.py`, and set `triton_export.exporter_name` to that name. Only `fil` exists today.

## What it does

1. Reads the version from the registry. If it is already tagged `triton_export=validated`, it returns the stored result and does nothing else.
2. Downloads the MLflow model and loads it with the loader registered for its flavor (`xgboost`: an `XGBClassifier`). A version with no run, a flavor with no loader, or a flavor block without `data` / `model_format` fails here.
3. Reads the run's `dataset_uri` tag and takes a sample from that Parquet file's `test` split. The sample is deterministic: time order, at least `min_rows_per_class` rows per label, up to `sample_rows` rows.
4. Builds the repository folder and loads it into `triton-validate`, under a name unique to this export (two exports of one model can run at once). The config and model file travel in the load request, so no folder is shared.
5. Runs the sample through Triton and through the MLflow model. Triton must answer no NaN, every probability must be within `atol`, and the top class must match on every row (unless the row is a near-tie).
6. Unloads the model. Then it uploads the folder and the expected results to the run, and sets the tags.

Any failure after the version is found tags it `triton_export=failed`, with the reason in `triton_export_error`, then raises the error again.

## Format

MLflow 3.18 saves XGBoost models as UBJ (`model.ubj`, `model_format: ubj` in `MLmodel`). Triton's FIL backend reads it as `model_type: "xgboost_ubj"`. JSON models (`model_format="json"`) map to `xgboost_json`. Any other format is refused before any work.

The config is written with auto-complete off (`--disable-auto-complete-config`), so what Triton serves is exactly the file. FIL then requires a `threshold` parameter: it is set to `0.5` and has no effect, because `predict_proba` returns the probabilities of every class.

## Hand-over for #145

On the version's run, under the run-relative path in `triton_export_path` (for example `triton/<sha12>-<id>`, so re-exports never overwrite objects in the append-only `mlflow-artifacts` bucket):

| Path | Contents |
|---|---|
| `<export_path>/repository/<model_name>/config.pbtxt` | The FIL config: CPU, `input__0` FP32 `[num_feature]`, `output__0` FP32 `[num_class]` |
| `<export_path>/repository/<model_name>/<version>/model.ubj` | The model file, byte for byte |
| `<export_path>/expected/sample.parquet` | The validation sample: `feat_*` (float32, training column order), `proba_0..proba_<n-1>` (the MLflow model's probabilities), `predicted_class`, `label` |

Model version tags:

| Tag | Value |
|---|---|
| `triton_export` | `validated` (set last) or `failed` |
| `triton_export_path` | Run-relative folder holding `repository/` and `expected/` |
| `triton_export_sha256` | One hash over every file's path and bytes under `staging` |
| `triton_export_atol` | The tolerance the check used, for example `1e-05` |
| `triton_export_error` | On failure: the error class and message, at most 250 characters (cleared on a successful retry) |

To check a production Triton, send it the `feat_*` columns and compare its output with the `proba_*` columns within `triton_export_atol`. NaN in a feature means missing: send it as binary data, because JSON cannot carry NaN.

A rerun on a validated version ignores settings changes and returns the stored result. To export again, delete the `triton_export` tag first.

## Settings

The `triton_export` group in `config/settings.yaml`, with the defaults:

| Key | Default | |
|---|---|---|
| `exporter_name` | `fil` | The registered exporter to run |
| `validation_url` | `http://triton-validate:8000` | Use `http://127.0.0.1:8010` from the host |
| `sample_rows` / `min_rows_per_class` | `1000` / `20` | Size of the validation sample |
| `atol` | `1e-5` | Allowed difference per probability |
| `max_batch_size` | `1024` | In the config and per inference request |
| `load_timeout_s` / `request_timeout_s` | `120` / `30` | |
| `retries` / `backoff_s` | `3` / `1.0` | For connection errors, 429 and 5xx only |

The Parquet test data is read with the training code's S3 settings (`load_s3_settings` in `guardian_layer.training.datasets.config`): the endpoint from `SUPABASE_S3_ENDPOINT` or `MLFLOW_S3_ENDPOINT_URL`, the region from `SUPABASE_S3_REGION` or `MLFLOW_S3_REGION` (environment first, then the repository `.env`), and the keys from `secrets/s3_access_key.txt` and `secrets/s3_secret_key.txt`. Missing settings fail the export before any model version is touched, so the version is not tagged `failed` for a configuration problem.

## The validation Triton

`triton-validate` is in `compose/services/compose.triton-staging.yml`. It runs `nvcr.io/nvidia/tritonserver:26.10-py3` on CPU, with explicit model control and an empty in-memory `/models` folder (the image has none, and Triton exits without one). It listens on `127.0.0.1:8010` on the host (container port `8000`), avoiding port conflicts with production Triton (`8000`-`8002`). Its logs go to the `logs-triton` index.

It does not run by default: it sits behind the `triton-validate` compose profile, so a plain `docker compose up` leaves it off. Whoever runs an export starts it first and stops it after. Start it (`--wait` returns once the healthcheck passes):

```powershell
docker compose -f compose/services/compose.triton-staging.yml up -d --wait triton-validate
```

Check it is ready (prints `200`):

```powershell
curl.exe -s -o NUL -w "%{http_code}" http://127.0.0.1:8010/v2/health/ready
```

Stop it after the export:

```powershell
docker compose -f compose/services/compose.triton-staging.yml stop triton-validate
```

Use `stop`, not `down`: `down` on this file stops `mlflow` too. The image is about 10 GB, so the first pull takes a while.

An export run while it is stopped fails with `TritonUnavailableError` and tags the version `failed`. Start it and run the export again.

## From Airflow (automatic)

`infra/airflow/dags/triton_export.py` runs one export with Triton started and stopped for it. Create the container once on the Docker host, at deploy time (it stays stopped):

```powershell
docker compose -f compose/services/compose.triton-staging.yml create triton-validate
```

After that the DAG uses only the container's name, through Docker's API, never the compose file. The MLflow webhook receiver triggers `triton_export` when a version is approved (#145, `docs/triton-deploy.md`). By hand, trigger it with:

```json
{"model_name": "short_window", "version": "3", "environment": "production"}
```

`model_name` is `short_window`, `long_window_24h` or the staging test model `staging_short_window`, `version` is a number, and `environment` is `production` (the default) or `staging`; Airflow refuses anything else before a task runs. The tasks:

1. `start_triton` starts `triton-validate` and waits up to 120 s until `/v2/health/ready` answers `200`. If the container was never created, it fails and names the `create` command above.
2. `export_model` is a `@task.docker` task: Airflow runs its body, `export_payload(export_to_triton(model_name, version))`, in the `guardian-training:local` image on `shared-backend`, and stores the returned dict (model name, version, artifact URI, sha256, reused) in XCom. The MLflow password and S3 keys come from the read-only `airflow_training_secrets` volume.
3. `stop_triton` stops Triton. It is a teardown task: it runs even when the export failed, and the run still ends `failed` when the export failed.
4. `mark_deployable` (training image) calls `mark_ready_to_deploy(model_name, version)`: `approval_status` becomes `deployable`. It refuses a version that is not `approved`, does not hold `candidate` or is not `validated`, and that fails the run. On a `deployable` or `deployed` version it does nothing.
5. `trigger_deploy` starts `deploy_model` with the same three values, run id `deploy__<environment>__<model_name>__v<version>`, without waiting. When that run already exists (a rerun of the export), it is skipped.

If `model_name` was never registered, MLflow 3.18 answers `403 Permission denied`, not "not found": its auth check refuses any version of a model that does not exist. A missing version of a registered model fails with `ModelVersionNotFoundError`.

Runs never overlap (`max_active_runs=1`, and Airflow runs one task at a time). A Triton someone started by hand is stopped when the DAG finishes.

## Live tests

`tests/mlops/triton/test_triton_export_live.py` registers small XGBoost models and runs the export against the real Triton. The tests are skipped unless both URLs are set, and a local MLflow store is enough. Start `triton-validate` first (see above) and stop it after. Run them from an empty folder, because a local store writes `mlruns/` in the current folder:

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///$((Get-Location).Path -replace '\\','/')/mlflow.db"
$env:TRITON_VALIDATE_URL = "http://127.0.0.1:8010"
uv run --project <repo> pytest <repo>/tests/mlops/triton/test_triton_export_live.py -v
```

They check five things:
- a version gets exported, validated and published;
- a rerun is a no-op;
- Triton serves the config as written;
- a model whose predictions diverge fails;
- a corrupted model file fails.

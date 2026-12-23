# MLflow tracking server and model registry (#138)

MLflow is where the MLOps pipeline logs training runs and registers models. Later stages read from it: #141 (training notebooks), #142 (comparison gate), #144/#145 (Triton export and deploy) and #146 (training DAGs). Reviewers approve a model by editing its approval tag in the MLflow UI.

| Part | Where it is stored (Supabase, #136/#137) |
|---|---|
| Runs, metrics, params, registered models, tags | schema `mlflow` in the `postgres` database |
| Users and permissions | the same schema `mlflow` |
| Artifacts (models, plots) | Storage bucket `mlflow-artifacts` (S3 protocol) |

A Supabase project has one database, `postgres`. MLflow logs in as `mlflow_user`, whose `search_path` is `mlflow` (`infra/supabase/01_create_users_supa_base.sql`), so all of its tables land in that schema. The tracking and auth tables have different names, so they share it.

Clients never hold storage credentials. MLflow runs with `--serve-artifacts`, so all uploads and downloads go through the server.

The services are in `compose/services/compose.mlops.yml` and are started through `docker-compose.prod.yml`, which also includes Airflow (`compose/services/compose.airflow.yml`):

| Service | What it does |
|---|---|
| `mlflow` | The server, built from `mlflow/Dockerfile` (official `ghcr.io/mlflow/mlflow:v3.18.0` plus the Postgres driver, boto3 and Flask-WTF) |
| `mlflow-users-init` | Creates the `airflow` user through MLflow's API (rerunnable) |

## 1. Prerequisites

- Docker Desktop running.
- The shared network: `docker network create shared-backend` (an "already exists" error is fine).
- `docker-compose.prod.yml` also includes other teams' services, and Compose reads every included file even when you name services. So `.env.prod` must define every variable `.env.example` lists, monitoring included (for example `ELASTIC_PASSWORD`, `ELASTICSEARCH_PASSWORD`, `GF_SECURITY_ADMIN_PASSWORD`, `OPENSEARCH_HOST`, `OPENSEARCH_PORT`, `OPENSEARCH_USER`), even though MLflow doesn't use them. It also needs `KAFKA_BOOTSTRAP` (production uses an external broker) and, on Linux, `DOCKER_GID` (`stat -c '%g' /var/run/docker.sock`), as `.env.example` explains.
- The Supabase values below, from the lead.

## 2. Settings and secrets

Settings go in `.env.prod` at the repo root (git-ignored, copied from `.env.example`), passed with `--env-file .env.prod`:

| Variable | Value |
|---|---|
| `MLFLOW_DB_HOST` | the Supabase pooler host (`aws-...pooler.supabase.com`) |
| `MLFLOW_DB_PORT` | `5432` (pooler, session mode), the default; MLflow requires SSL |
| `MLFLOW_DB_USER` | `mlflow_user.<project-ref>` (the pooler needs the project ref in the user name) |
| `MLFLOW_DB_NAME` | `postgres`, the default |
| `MLFLOW_S3_ENDPOINT_URL` | `https://<project-ref>.storage.supabase.co/storage/v1/s3` |
| `MLFLOW_S3_REGION` | the project's region, for example `eu-west-1` |

If one is missing, `mlflow` stops at startup with a message naming it (`docker logs mlflow`).

Every password and key is a Docker secret: a file in `secrets/` (git-ignored). Each file holds one value on one line; Windows line endings are fine.

| File | Used for | Rule |
|---|---|---|
| `secrets/mlflow_db_password.txt` | Supabase role `mlflow_user` | from the lead |
| `secrets/s3_access_key.txt`, `secrets/s3_secret_key.txt` | Supabase Storage S3 access keys | from the lead |
| `secrets/mlflow_admin_password.txt` | MLflow `admin` user | shared team value, from the lead |
| `secrets/mlflow_airflow_password.txt` | MLflow `airflow` service user | shared team value, from the lead |
| `secrets/mlflow_flask_secret_key.txt` | key the login pages sign their CSRF tokens with; keep it the same across restarts | long random value, e.g. `openssl rand -hex 32 > secrets/mlflow_flask_secret_key.txt` |
| `secrets/mlflow_webhook_encryption_key.txt` | Fernet key MLflow encrypts webhook secrets in Postgres with (#145); keep it the same across restarts | Fernet key, e.g. `uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())" > secrets/mlflow_webhook_encryption_key.txt` |
| `secrets/smtp_password.txt` | SMTP login the comparison gate emails reviewers with (#142) | from the lead |
| `secrets/gate_reviewers.txt` | reviewer addresses the gate emails, one per line (#142) | from the lead |

The database is shared, so the MLflow users are too. The first server start created `admin` with the password that was in its file, and `mlflow-users-init` created `airflow` the same way. Later starts ignore other values, so everyone uses the same two passwords. To change one, use MLflow's update-password API as `admin`.

## 3. Start

Always name the services. A plain `docker compose -f docker-compose.prod.yml up` starts every team's stack.

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml up -d --build mlflow mlflow-users-init
```

`mlflow` starts first (it creates or upgrades its tables in schema `mlflow`), then `mlflow-users-init` once `mlflow` is healthy. Check with `docker inspect mlflow --format '{{.State.Health.Status}}'`, which should say `healthy`. The UI is at <http://127.0.0.1:5000>; the port is bound to `127.0.0.1` only.

Supabase's pooler (session mode) allows 15 connections for `mlflow_user`. MLflow opens three database engines per worker (runs, model registry, users), and its parent process keeps 2 connections. So it runs 1 worker with at most 3 connections per engine, 11 in total, and its job runner is off (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`; the project runs no MLflow jobs). With the defaults it opened more, and requests failed with 401 once the pooler refused them.

## 4. Users and permissions

| User | Rights |
|---|---|
| `admin` | MLflow admin: everything, including managing users and editing any tag in the UI |
| `airflow` | Service account: creates experiments, runs and registered models. MLflow gives the creator MANAGE on what it creates. It can't create users (403). |
| anyone else logged in | `default_permission = READ`: can only look |
| not logged in | 401 on the UI and API; only `/health` answers without a login |

## 5. Approval tags and the comparison gate (#142)

Every registered model version carries the tag `approval_status` (key: the `mlflow.approval_tag` setting), with one of seven values (`ApprovalStatus` in `src/guardian_layer/models/mlops.py`):

| Value | Set by | Meaning |
|---|---|---|
| `unchecked` | registration | not compared with production yet |
| `pending` | comparison gate | passed the gate; holds the `candidate` alias and waits for a reviewer |
| `approved` | reviewer (#143) | approved; waits for a validated Triton export |
| `rejected` | gate or reviewer | failed a rule, or a reviewer said no |
| `expired` | gate or hourly job | pending for longer than `candidate_max_age_hours`, or replaced by a newer candidate |
| `deployable` | `mark_deployable` | approved, holds `candidate` and its `triton_export` tag is `validated` (#144); may be deployed (#145) |
| `deployed` | deployment (#145) | served by Triton |

```
unchecked ──gate pass──▶ pending ──reviewer──▶ approved ──export validated──▶ deployable ──deployed──▶ deployed
    │                       │                    (#143)        (mark_deployable)            (#145)
    └──gate fail──▶ rejected├──48 h / superseded──▶ expired
                            └──reviewer──▶ rejected
```

Any other status change is refused. At most one version per model holds the `candidate` alias; the gate moves it to each version that passes.

**The gate.** The training DAGs (#146) call `run_gate(model_name, version)` from `guardian_layer.mlops.gate.gate` in an Airflow task that runs in the training image (no command line). It returns `pending` (passed) or `rejected`; a rejection is a result, not a failed task. Besides the MLflow login, the task needs `SUPABASE_S3_ENDPOINT` and `SUPABASE_S3_REGION` (or the `MLFLOW_S3_*` pair) in its environment and the S3 key files in `secrets/`, because the gate downloads the candidate's dataset from S3 itself; `triton_export.py` shows the environment mapping. It only acts on an `unchecked` version: a rerun on any other status changes nothing, except that a `pending` version whose email never went out gets it again. The gate:

1. reads the candidate run's `f1_macro`, `fpr` and `model_size_mb` metrics and its `dataset_uri` / `dataset_hash` tags (names: `mlflow.dataset_uri_tag` / `mlflow.dataset_hash_tag`, which training writes too; missing or not finite: the version stays `unchecked` and the call raises);
2. downloads that dataset (its SHA-256 must match `dataset_hash`) and rescores the `production` alias holder on its test split, so both models are measured on the same rows. The model is loaded through its MLflow flavor with the shared loaders in `mlops/model_loading` (the ones the Triton export uses), so any classic ML library with a registered loader works; its threshold, feature columns and classes come from the run's `training/model/meta.json`. A dropped model or `meta.json` download is retried up to `rescore_attempts` times (the dataset download relies on boto3's own retries). If production still can't be rescored, or can't be loaded at all (no loader for its flavor, an unreadable file, or features, cleaning or classes that changed since it was trained), the gate task fails and the version stays `unchecked`: the gate never compares against metrics measured on another dataset. After a feature change, that means a person must act before a new candidate can pass, for example by removing the `production` alias so the first-model limits apply;
3. checks every rule and logs `comparison.json` and `comparison.md` on the candidate run (metrics, limits, thresholds used, verdict, reason) in a new `comparison/<id>/` folder per attempt, because the artifact store is append-only, and records that folder in the version's `comparison_path` tag;
4. on pass: sets the `candidate` alias, `pending_since` and `approval_status=pending`, then expires the previous `pending` candidate with `rejection_reason=superseded`, then emails the reviewers a link to the version and writes `notified_at`. Promoting first means a failed promote leaves the previous candidate untouched, and a failed expire leaves a pending version without the alias, which the hourly expiry still finds. The email is tried `smtp_send_attempts` times (default 2, `smtp_retry_delay_seconds` apart) when the connection drops before sending; a drop while sending is not retried, because the server may already have the message, so the task fails and its rerun sends it again (`notified_at` is written only after a send). A previous candidate that was already `approved` or `deployable` keeps its status but loses the alias and gets `superseded_by=<new version>`: it was replaced before it was deployed and is no longer deployable;
5. on fail: sets `approval_status=rejected` and `rejection_reason` (every failed rule) and removes the alias if the version held it.

Rules (limits inclusive), with a production model / without one (first model):

| Metric | With production | First model |
|---|---|---|
| `f1_macro` | ≥ production − `max_f1_drop` | ≥ `first_model_min_f1` |
| `fpr` | ≤ production + `max_fpr_rise` | ≤ `first_model_max_fpr` |
| `model_size_mb` | ≤ production × `max_size_ratio` | ≤ `first_model_max_size_mb` |

The limits, tag names, aliases, SMTP server and `mlflow_ui_url` (the browser address used in the email link, not the Docker-internal `MLFLOW_TRACKING_URI`) are the `comparison_gate` block of `config/settings.yaml` (the SMTP host, port, sender and username can also be overridden with `GUARDIAN_SMTP_*` environment variables); changing a limit needs no code change. Two secret files in `secrets/` hold the rest: `smtp_password.txt` and `gate_reviewers.txt` (one reviewer address per line). `training-secrets-init` copies them from `./secrets` when present; without them the stack still starts, failure/insufficient-data alerts are skipped cleanly, and passing-candidate gate notifications fail until the files exist.

**Expiry.** The Airflow DAG `expire_candidates` calls `expire_stale_candidates()` from `guardian_layer.mlops.gate.expiry` hourly, in the training image: every `pending` version older than `candidate_max_age_hours` (default 48) becomes `expired` with `rejection_reason=expired` and loses the alias if it holds it. It searches for pending versions rather than reading the `candidate` alias, so a pending version that lost the alias (a race or a manual edit) still expires. A pending version whose `pending_since` is missing, unreadable or has no timezone can never be approved, so it expires at once with `rejection_reason=invalid pending_since`. `approved` versions do not expire; a version approved or deleted while the job runs is skipped, and any other MLflow error fails the run.

**Enforcement.** Approving (#143) must call `guardian_layer.mlops.gate.can_approve(model_name, version)` first: it allows a version that holds `candidate`, is `pending` and is younger than `candidate_max_age_hours`. Deploying (#145) must call `can_deploy(model_name, version)`: it allows a version that holds `candidate` and is `deployable`. `CandidateLifecycle.mark_deployable` moves `approved` to `deployable` only when the version holds `candidate` and its `triton_export` tag is `validated`, and `mark_deployed` moves `deployable` to `deployed`; both write the status tag last. #145's event-driven flow calls them: after an approval, the webhook receiver runs `triton_export`; when it succeeds it calls `mark_deployable`, and `deploy_model` calls `can_deploy` before deploying and `mark_deployed` after. Editing the tag by hand does not make a version eligible.

**Deploy on approval (#145).** MLflow's webhook `deploy-on-approval` (event `model_version_tag.set`) posts every tag change, signed with HMAC-SHA256, to `mlflow-webhook-receiver` at `http://mlflow-webhook-receiver:8090/webhooks/mlflow`. The receiver checks the signature (and that it is at most `mlflow_webhook.replay_window_s` old), ignores every tag other than `approval_status=approved`, and starts `triton_export` for production models through Airflow's REST API as user `webhook-receiver`. MLflow sends webhooks only to https and public addresses unless told otherwise, so `mlflow` sets `MLFLOW_WEBHOOK_ALLOWED_SCHEMES=http,https` and `MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS=true`. Only an admin can create webhooks: the one-shot `mlflow-webhook-init` logs in as `admin` and creates the webhook, or updates it, with the secret in `secrets/mlflow_webhook_secret.txt`; a rerun is safe. Setup and recovery are in `docs/triton-deploy.md`.

## 6. Smoke test and live tests

The smoke test (`src/guardian_layer/mlops/smoke_test.py`) runs as `airflow`. It:
1. creates a run in experiment `smoke-test`,
2. logs params, metrics, a plot and a tiny scikit-learn model,
3. registers it as `smoke-test-model` with alias `smoke` and `approval_status=pending`,
4. loads the model back, predicts, and downloads its artifacts,
5. deletes the registered model, even if a step failed. The run stays visible in the UI.

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export MLFLOW_TRACKING_USERNAME=airflow
export MLFLOW_TRACKING_PASSWORD="$(tr -d '\r\n' < secrets/mlflow_airflow_password.txt)"
export PYTHONIOENCODING=utf-8   # Windows: MLflow prints emoji the default console encoding can't
uv run python -m guardian_layer.mlops.smoke_test        # exit code 0 = passed
uv run pytest tests/mlops/test_mlflow_live.py -v         # 4 passed
```

Without `MLFLOW_TRACKING_URI`, `tests/mlops/test_mlflow_live.py` is skipped. That's why CI, which has no MLflow service, stays green.

## 7. Training notebooks (#141) and orchestration DAGs (#146)

The short- and long-window Python training modules are in
`infra/airflow/training/`. Install their runtime
dependencies with `uv sync --group training`, then open and run either notebook
with the repository's `.venv` Python kernel.

Set the tracking variables in the notebook's environment before running all
cells. In PowerShell:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$env:MLFLOW_TRACKING_USERNAME = "airflow"
$env:MLFLOW_TRACKING_PASSWORD = (Get-Content secrets\mlflow_airflow_password.txt -Raw).Trim()
```

Set `GUARDIAN_TRAINING_DATASET` to a local Parquet file to override dataset
discovery. Otherwise, each notebook selects the latest Parquet under its
`short/` or `long/` prefix in the `datasets` bucket. The selected file must
contain the training schema and non-empty chronological train, validation, and
test splits.

Each successful run logs its parameters, evaluation metrics, plots, dataset and
source tags, local `BaselineModel` files, and the XGBoost MLflow model flavor.
The registered candidates are `short_window` and `long_window_24h`; each new
version is tagged `approval_status=unchecked` until the comparison gate (section 5)
checks it. The MLflow experiments are named
`guardian-training-short` and `guardian-training-long`.

For multiclass evaluation, the ROC and precision-recall plots are one-vs-rest:
each class is plotted against all remaining classes.

### Orchestration DAGs (#146)

`train_short_models` (02:00 UTC) and `train_long_models` (03:00 UTC) each expand
a mapped TaskGroup per configured model (`short_window` / `long_window_24h`
today). Per model:

1. **`build_dataset`** — `guardian_layer.mlops.orchestration.build.run_dataset_build`
   with `start_time=data_interval_start` and `end_time=data_interval_end`
   (reuses an already-committed artifact for that interval on reruns so the
   same logical day never duplicates Parquets or trips on an advanced checkpoint).
2. **`require_dataset`** — with too little data, or a train/val/test split that
   would be empty, the build step emails reviewers (best-effort) and returns
   `ok=False`; this task raises `AirflowSkipException` (no retries). The windows
   are kept for the next run. Sibling models keep running.
3. **`train_and_publish`** — downloads the built S3 URI, passes both the local
   file (`GUARDIAN_TRAINING_DATASET`) and canonical S3 URI
   (`GUARDIAN_TRAINING_DATASET_URI`) to the horizon training module, and
   publishes with the `airflow` MLflow account. Skips fit/register when this
   Airflow run (or the same DAG + dataset URI + Git commit) already has a version.
4. **`compare_gate`** — `run_gate(model_name, version)`; `rejected` is a result,
   not a task failure.

Retries and schedules are loaded from `training_orchestration` in the mounted
`config/settings.yaml` (with `GUARDIAN_TRAINING_*` environment overrides):
`retries=3`, exponential backoff, `retry_delay_seconds=60`. Final failures use
`on_failure_callback` email with the Airflow task log URL and OpenSearch
`logs-airflow-*` pointers. Task logs land on the shared `root_airflow_logs`
volume tailed by Fluent Bit (#139).

```powershell
docker network create shared-backend
docker compose --env-file .env.prod -f docker-compose.prod.yml up -d --build mlflow mlflow-users-init
docker compose --env-file .env.prod -f docker-compose.prod.yml --profile training-build build airflow training-runner
docker compose --env-file .env.prod -f docker-compose.prod.yml up -d airflow
```

Open <http://127.0.0.1:8080> and unpause both DAGs. Set `GUARDIAN_DATABASE_URL`
(prefer `training_writer`) and the SMTP secrets used by #142
(`secrets/smtp_password.txt`, `secrets/gate_reviewers.txt`) before running.
Airflow's standalone command creates its local admin account; retrieve its generated
password from the Airflow container logs and keep it private. The
`training-secrets-init` service copies the MLflow `airflow` API password,
Supabase S3 keys, and SMTP secrets into a local named volume for task containers;
it never logs their values.

A manually run notebook still records `manual` for the Airflow DAG/run tags.

## 8. Acceptance checks

Run metadata is in schema `mlflow` (psql in a throwaway container; the host and user come from `.env`):

```bash
MLFLOW_DB_HOST="$(grep '^MLFLOW_DB_HOST=' .env | cut -d= -f2- | tr -d '\r')"
MLFLOW_DB_USER="$(grep '^MLFLOW_DB_USER=' .env | cut -d= -f2- | tr -d '\r')"
docker run --rm -e PGPASSWORD="$(tr -d '\r\n' < secrets/mlflow_db_password.txt)" postgres:16-alpine \
  psql "host=$MLFLOW_DB_HOST port=5432 dbname=postgres user=$MLFLOW_DB_USER" \
  -c "select run_uuid, status from mlflow.runs order by start_time desc limit 2"
```

Artifacts are in the bucket (listed from inside the `mlflow` container, which has the S3 keys as secret files):

```bash
docker exec mlflow python -c "import boto3, os; key, secret = (open('/run/secrets/' + n).read().strip() for n in ('s3_access_key', 's3_secret_key')); s3 = boto3.client('s3', endpoint_url=os.environ['MLFLOW_S3_ENDPOINT_URL'], aws_access_key_id=key, aws_secret_access_key=secret); print([o['Key'] for o in s3.list_objects_v2(Bucket='mlflow-artifacts', MaxKeys=20).get('Contents', [])])"
```

They also show in the Supabase dashboard under Storage → `mlflow-artifacts`.

To check that a restart loses nothing, run `docker compose --env-file .env.prod -f docker-compose.prod.yml restart mlflow`. Once it's healthy again, the runs are still listed and their artifacts still download (`/get-artifact?path=plots/loss.png&run_uuid=<run id>` returns 200 when logged in).

To check that a request without a login is rejected:

```bash
curl -s -o /dev/null -w "%{http_code}\n" "http://127.0.0.1:5000/api/2.0/mlflow/experiments/search?max_results=1"   # 401
```

**User acceptance test (tag edit in the UI):**
1. Register a model version that stays (the smoke test deletes its own). For example, run steps 1-3 of the smoke test from a Python shell with `guardian_layer.mlops.smoke_test`'s `create_run`, `log_test_model` and `register_test_model`, using a model name such as `uat-tag-model`.
2. Open <http://127.0.0.1:5000> and log in as `admin`.
3. Go to Models → `uat-tag-model` → its version → Tags. Change `approval_status` from `pending` to `approved` and save.
4. Refresh the page: the tag shows `approved`.
5. Delete `uat-tag-model` (Models → ⋮ → Delete).

## 9. Open points for the lead

- Supabase S3 access keys bypass RLS and can reach every bucket, not only `mlflow-artifacts` ([Supabase docs](https://supabase.com/docs/guides/storage/s3/authentication)). So the append-only rule in `infra/supabase/bucket_access.sql` doesn't bind MLflow, which uses those keys.
- Approvals and deployments are enforced by `can_approve` and `can_deploy` (section 5): a manual `approved` tag on a version without the `candidate` alias is not deployable. `airflow` owns the versions it registers, so it can still write `approval_status=approved` on the current candidate; if only humans may approve, #143 needs separate permissions.

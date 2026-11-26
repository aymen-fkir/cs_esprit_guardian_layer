# MLflow tracking server and model registry (#138)

MLflow is where the MLOps pipeline logs training runs and registers models. Later stages read from it: #141 (training notebooks), #142 (comparison gate), #144/#145 (Triton export and deploy) and #146 (training DAGs). Reviewers approve a model by editing its approval tag in the MLflow UI.

| Part | Where it is stored |
|---|---|
| Runs, metrics, params, registered models, tags | Postgres database `mlflow` |
| Users and permissions | Postgres database `mlflow_auth` |
| Artifacts (models, plots) | S3 bucket `mlflow-artifacts`: SeaweedFS locally, Supabase Storage later |

Clients never hold storage credentials. MLflow runs with `--serve-artifacts`, so all uploads and downloads go through the server.

The services are in `docker-compose.mlops.yml` and are started through the root `docker-compose.yml` (it reuses `postgres` from `docker-compose.monitoring.yml`):

| Service | What it does |
|---|---|
| `mlflow-postgres-init` | Creates the `mlflow` role and the `mlflow` and `mlflow_auth` databases (rerunnable) |
| `seaweedfs` | Local S3 stand-in, profile `local-storage` only |
| `seaweedfs-init` | Creates the `mlflow-artifacts` bucket (rerunnable), profile `local-storage` only |
| `mlflow` | The server, built from `mlflow/Dockerfile` (official `ghcr.io/mlflow/mlflow:v3.18.0` plus the Postgres driver, boto3 and Flask-WTF) |
| `mlflow-users-init` | Creates the `airflow` user through MLflow's API (rerunnable) |

## 1. Prerequisites

- Docker Desktop running.
- The shared network: `docker network create shared-backend` (an "already exists" error is fine).
- The root compose file also reads other teams' services, so these must be set in your shell or `.env`, even though MLflow doesn't use them: `ELASTIC_PASSWORD`, `ELASTICSEARCH_PASSWORD`, `GF_SECURITY_ADMIN_PASSWORD`.

## 2. Secrets

Every password and key is a Docker secret: a file in `secrets/` (git-ignored). Each file holds one value on one line; Windows line endings are fine.

| File | Used for | Rule |
|---|---|---|
| `secrets/postgres_password.txt` | existing Postgres superuser (monitoring) | already there |
| `secrets/mlflow_db_password.txt` | Postgres login role `mlflow` | any strong value |
| `secrets/mlflow_admin_password.txt` | MLflow `admin` user, created on the first start only | at least 12 characters |
| `secrets/mlflow_airflow_password.txt` | MLflow `airflow` service user | at least 12 characters |
| `secrets/mlflow_flask_secret_key.txt` | key the login pages sign their CSRF tokens with; keep it the same across restarts | long random value |
| `secrets/s3_access_key.txt`, `secrets/s3_secret_key.txt` | S3 keys: SeaweedFS's identity locally, the Supabase S3 keys later | no quotes or backslashes |

Example (Git Bash):

```bash
printf 'pg-local-mlflow-%s\n' "$(openssl rand -hex 8)" > secrets/mlflow_db_password.txt
printf 'mlflow-admin-%s\n' "$(openssl rand -hex 10)" > secrets/mlflow_admin_password.txt
printf 'airflow-mlflow-%s\n' "$(openssl rand -hex 10)" > secrets/mlflow_airflow_password.txt
openssl rand -hex 32 > secrets/mlflow_flask_secret_key.txt
printf 'mlflowlocal%s\n' "$(openssl rand -hex 6)" > secrets/s3_access_key.txt
openssl rand -hex 24 > secrets/s3_secret_key.txt
```

The admin password is read only when the `admin` user doesn't exist yet. After that, MLflow ignores it, and changing the file does not change the password (use MLflow's update-password API).

## 3. Start

Always name the services. A plain `docker compose up` starts every team's stack.

```bash
docker compose --profile local-storage up -d --build mlflow mlflow-users-init
```

Compose starts `postgres`, `mlflow-postgres-init`, `seaweedfs` and `seaweedfs-init` first, then `mlflow` once its stores are ready, then `mlflow-users-init` once `mlflow` is healthy. Check with `docker inspect mlflow --format '{{.State.Health.Status}}'`, which should say `healthy`. The UI is at <http://127.0.0.1:5000>.

Ports are bound to `127.0.0.1` only: MLflow on 5000, SeaweedFS S3 on 8333.

## 4. Users and permissions

| User | Rights |
|---|---|
| `admin` | MLflow admin: everything, including managing users and editing any tag in the UI |
| `airflow` | Service account: creates experiments, runs and registered models. MLflow gives the creator MANAGE on what it creates. It can't create users (403). |
| anyone else logged in | `default_permission = READ`: can only look |
| not logged in | 401 on the UI and API; only `/health` answers without a login |

## 5. Approval tags

Every registered model version carries the tag `approval_status`, with one of three values (`ApprovalStatus` in `src/guardian_layer/models/mlops.py`):

| Value | Meaning |
|---|---|
| `pending` | set when the version is registered |
| `approved` | set by a reviewer in the MLflow UI |
| `rejected` | set by a reviewer in the MLflow UI |

The tag key is the `mlflow.approval_tag` setting in `config/settings.yaml`.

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

## 7. Acceptance checks

Run metadata is in Postgres:

```bash
docker exec -e PGPASSWORD="$(tr -d '\r\n' < secrets/mlflow_db_password.txt)" postgres \
  psql -h localhost -U mlflow -d mlflow -c "select run_uuid, status from runs order by start_time desc limit 2"
```

Artifacts are in the bucket (curl signs the request itself):

```bash
curl -s --aws-sigv4 "aws:amz:us-east-1:s3" \
  --user "$(tr -d '\r\n' < secrets/s3_access_key.txt):$(tr -d '\r\n' < secrets/s3_secret_key.txt)" \
  "http://127.0.0.1:8333/mlflow-artifacts?list-type=2&max-keys=200" | grep -o '<Key>[^<]*</Key>'
```

To check that a restart loses nothing, run `docker compose restart mlflow`. Once it's healthy again, the runs are still listed and their artifacts still download (`/get-artifact?path=plots/loss.png&run_uuid=<run id>` returns 200 when logged in).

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

## 8. Switching to Supabase (#136 / #137)

Nothing in the image or the scripts changes. Set these values (shell or `.env`) and point the secret files at the Supabase credentials:

| Value | Local default | Supabase |
|---|---|---|
| `MLFLOW_DB_HOST` | `postgres` | the Supabase Postgres host |
| `MLFLOW_DB_PORT` | `5432` | `5432` (direct) or the pooler port |
| `MLFLOW_DB_USER` | `mlflow` | the role #136 provides for MLflow |
| `MLFLOW_DB_NAME` / `MLFLOW_AUTH_DB_NAME` | `mlflow` / `mlflow_auth` | see the open point below |
| `MLFLOW_S3_ENDPOINT_URL` | `http://seaweedfs:8333` | `https://<project-ref>.supabase.co/storage/v1/s3` |
| `MLFLOW_ARTIFACT_BUCKET` | `mlflow-artifacts` | `mlflow-artifacts` |
| `secrets/s3_access_key.txt`, `secrets/s3_secret_key.txt` | SeaweedFS identity | Supabase S3 access keys |
| `secrets/mlflow_db_password.txt` | local role password | the Supabase role password |

Then start without the `local-storage` profile: `docker compose up -d --build mlflow mlflow-users-init`. `mlflow` doesn't wait for `seaweedfs-init` when that service isn't enabled.

Open points for the lead:
- Supabase S3 access keys bypass RLS and can reach every bucket, not only `mlflow-artifacts` ([Supabase docs](https://supabase.com/docs/guides/storage/s3/authentication)).
- A Supabase project comes with one `postgres` database. Whether `mlflow` and `mlflow_auth` can be separate databases there, or need to be schemas, is decided when switching.
- `airflow` owns the model versions it registers, so it can also set `approval_status=approved` itself. If only humans may approve, that needs a rule in #142/#145 or separate permissions.

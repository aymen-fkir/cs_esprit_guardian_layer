# Triton deploy of approved models (#145)

A model version that a reviewer approves in MLflow is exported, deployed to the production Triton and checked, with no one running a command. If any step fails, the deploy puts back what Triton served before and emails the gate reviewers.

## How it works

```
reviewer sets approval_status=approved (MLflow UI)
  → MLflow webhook deploy-on-approval (event model_version_tag.set, HMAC-signed)
  → mlflow-webhook-receiver: checks the signature, keeps only approval_status=approved
  → Airflow REST API: starts triton_export, run id approved__<model>__v<n>
  → triton_export: start_triton → export_model → mark_deployable → trigger_deploy
                                              └→ stop_triton (teardown)
  → deploy_model, run id deploy__<environment>__<model>__v<n>: one docker task
  → Triton serves the version; aliases move; approval_status=deployed
```

- `mark_deployable` sets `approval_status=deployable`. It refuses a version that is not `approved`, does not hold `candidate`, or has no `triton_export=validated` tag; the export run then fails and no deploy starts. A rerun on a `deployable` or `deployed` version does nothing.
- `deploy_model` runs `guardian_layer.mlops.deploy.deploy.deploy_model(model_name, version, environment)` in the training image. Steps, each logged at INFO: check (a `deployed` version is skipped), snapshot (what Triton serves, who holds `production` and `previous`), fetch the export from MLflow and check its sha256, back up the served version to `triton-backup`, upload the new one to `triton-models`, stage it on the repository volume, load it on Triton, health check (Triton's predictions on `expected/sample.parquet` within `triton_export_atol`, and only the new version `READY`), then aliases: `previous` → the old `production`, `production` → the new version, `candidate` removed, and `approval_status=deployed` last.
- On failure after something served changed, it rolls back: the volume (old config and version folder), Triton (reload the old version, or unload if Triton served nothing), and the aliases. It then asks Triton what it serves: anything but the old version makes the rollback "failed at: verify Triton". Then it emails `[guardian-layer] deploy failed: <model> v<n> (<environment>)` with the failed step, the error and the rollback result, and the task fails. A setup failure (MLflow sign-in, Supabase sign-in) emails the same alert with step `setup`.
- `reconcile_triton` runs hourly. For each production model it compares Triton's `READY` versions with the `production` alias. A mismatch, more than one `READY` version, or an unreachable Triton sends `[guardian-layer] Triton and production disagree: ...` and fails the task. Staging is not checked.
- Any failed task in `triton_export`, `deploy_model` or `reconcile_triton` also sends Airflow's failure email, `[Guardian] <dag>.<task> failed` (the training DAGs' callback, same mail files). It covers what the alerts above miss, such as a failed export or a killed task; a failed deploy or reconcile can send both emails.

| Environment | Triton | Repository volume | Bucket folders | Models |
|---|---|---|---|---|
| `production` | `triton` (`http://triton:8000`, host `127.0.0.1:8000-8002`) | `triton_repository` | `triton-models/<model>/<n>/`, `triton-backup/<model>/<n>/` | `short_window`, `long_window_24h` |
| `staging` | `triton-staging` (`http://triton-staging:8000`, host `127.0.0.1:8020`, profile `triton-staging`) | `triton_repository_staging` | same, under `staging/` | `staging_short_window` |

The receiver starts production runs only. Staging runs are started by hand (see the staging test).

Logs reach OpenSearch with nothing to set up: Airflow task logs in `logs-airflow`, `mlflow-webhook-receiver` and `mlflow-webhook-init` in `logs-mlflow`, both Tritons in `logs-triton`.

## Settings and secrets

`config/settings.yaml`, group `triton_deploy`: buckets, `previous_alias`, `supabase_user_email` (set it to the deployer's email), bucket timeout and retries, and the two environments above. Triton timeouts and retries come from `triton_export`. Group `mlflow_webhook`: replay window, Airflow URL and user, the export DAG id, webhook name and receiver URL.

`.env`:

| Variable | Value |
|---|---|
| `SUPABASE_URL` | `https://<project-ref>.supabase.co` |
| `SUPABASE_PUBLISHABLE_KEY` | the project's publishable key (public; RLS limits it) |

Secret files in `secrets/` (git-ignored, one value per file):

| File | Read by | Value |
|---|---|---|
| `secrets/supabase_deploy_password.txt` | the deploy task (staged into `airflow_training_secrets`) | the deployer Auth user's password |
| `secrets/mlflow_webhook_secret.txt` | `mlflow-webhook-init`, `mlflow-webhook-receiver` | long random value |
| `secrets/mlflow_webhook_encryption_key.txt` | `mlflow` | Fernet key MLflow encrypts stored webhook secrets with (must stay the same across restarts) |
| `secrets/airflow_webhook_password.txt` | `airflow-users-init`, `mlflow-webhook-receiver` | long random value |

The alerts use the gate's mail files, `secrets/smtp_password.txt` and `secrets/gate_reviewers.txt` (see `docs/mlflow-setup.md`). The stack starts without them, but `deploy_model` and `reconcile_triton` then fail at their first step, before they change anything.

A random value, written without a BOM:

```powershell
uv run python -c "import pathlib, secrets; pathlib.Path('secrets/mlflow_webhook_secret.txt').write_text(secrets.token_urlsafe(32))"
uv run python -c "import pathlib; from cryptography.fernet import Fernet; pathlib.Path('secrets/mlflow_webhook_encryption_key.txt').write_text(Fernet.generate_key().decode())"
```

## One-time setup

1. Supabase, in the dashboard: create the deployer user (Authentication > Users > Add user, auto-confirm), with the email from `supabase_user_email` and the password in `secrets/supabase_deploy_password.txt`. Copy its user id. Check the `triton-models` and `triton-backup` buckets exist and are private.
2. In a copy of `infra/supabase/bucket_access.sql`, replace every `<deployer-uuid>` with that id and run it in the SQL editor. Don't commit the id. See `docs/SupabaseBucketConfig.md`.
3. Write the other two secret files and the `.env` values above.
4. Set `triton_deploy.supabase_user_email` in `config/settings.yaml` first: the image copies `config/` at build time. Then rebuild the training image, which the receiver and the init use:

   ```powershell
   docker compose --env-file .env.prod -f docker-compose.prod.yml --profile training-build build training-runner
   ```

5. Start the MLOps side. `triton-repository-init` gives both volumes to the training image's user, so start it before the first deploy:

   ```powershell
   docker compose up -d mlflow triton-repository-init triton mlflow-webhook-receiver mlflow-webhook-init
   ```

   `docker compose logs mlflow-webhook-init` should end without an error; it creates the webhook or updates it, so a rerun is safe.
6. Restart Airflow so it gets the new environment, the staged secret and the `webhook-receiver` user:

   ```powershell
   docker compose -f docker-compose.airflow.yml up -d
   ```

7. Unpause the DAGs:

   ```powershell
   docker exec airflow airflow dags unpause triton_export
   docker exec airflow airflow dags unpause deploy_model
   docker exec airflow airflow dags unpause reconcile_triton
   ```

## Releasing #194

From #194 on, the Flink job reads the `meta.json` in the served version's folder. Versions exported before #194 don't have that file, and Flink then stops instead of guessing thresholds. Release in this order:

1. Build the new training image (step 4 of the one-time setup).
2. Export and deploy a version made after #194. A rerun isn't enough: the deploy skips a version that is already `deployed`.
3. Check that the file is on the volume, `<n>` being the version Triton serves:

   ```powershell
   docker run --rm --user 10001:0 -v triton_repository:/repo alpine:3.20.3 ls /repo/<model>/<n>/meta.json
   ```

4. Rebuild the Flink image and recreate its containers. A restart isn't enough: the job code and `config/settings.yaml` are baked into the image, and the containers need the new `triton_repository` mount.

   ```powershell
   docker compose --env-file .env.prod -f docker-compose.prod.yml build jobmanager
   docker compose --env-file .env.prod -f docker-compose.prod.yml up -d jobmanager taskmanager job-submitter raw-ingestor-submitter static-check-submitter model-inference-submitter
   ```

   All the submitters are named because a new jobmanager needs every job submitted again.

## When something goes wrong

**A lost approval event** (Airflow was down through MLflow's retries; the reconciler can't see it, Triton still matches `production`). Start the export by hand, with the run id the receiver would have used (PowerShell 7.3 or later passes the inner double quotes as they are):

```powershell
docker exec airflow airflow dags trigger triton_export --run-id approved__short_window__v3 --conf '{"model_name": "short_window", "version": "3", "environment": "production"}'
```

**A failed run.** Run ids are fixed, so a new trigger with the same id is refused (the receiver answers "already started"), and a rerun of `triton_export` skips `trigger_deploy`. Fix the cause, then clear the failed run in the Airflow UI (the run > Clear). The deploy starts again from its first step; a rolled-back version is still `deployable` and holds `candidate`.

**A crash between alias moves** (the task was killed after the load: `approval_status` still `deployable`, `candidate` gone). Set `candidate` back on the version as MLflow `admin`, then clear the run. The deploy sees Triton already serves the version and resumes at the health check.

**A killed task** (the 30-minute `execution_timeout`, a worker restart). A killed deploy can't roll back; Airflow marks the run failed and sends its failure email. The last `Deploy step` line in the task log says how far it got. Before `stage`, nothing served changed. From `stage` on, clearing the run is still safe: the next run removes what the killed one left on the volume, or resumes if Triton already serves the version. If that run fails, it rolls back like any deploy, including a version the killed run loaded but never checked. A deploy of a later version also removes the leftover, unless the killed run had already loaded it. If Triton restarts in between, a half-written model folder fails to load on its own while the other models still load (`--exit-on-error=false`), and `reconcile_triton` reports it.

**Rollback by hand** (the automatic rollback failed; the alert names the step). Work on the volume as the training image's user (`10001:0`), or later deploys can't change the files you write:

1. See what is on the volume: `docker run --rm --user 10001:0 -v triton_repository:/repo alpine:3.20.3 ls -R /repo/<model>`.
2. Put the old version back. Its folder `<model>/<old>/` stays on the volume after a deploy. If it is gone, take its files from `triton-models/<model>/<old>/` (uploaded when `<old>` was deployed) or `triton-backup/<model>/<old>/`, into a local `restore/` folder. Then open a shell on the volume with `docker run --rm -it --user 10001:0 -v triton_repository:/repo -v ${PWD}/restore:/restore alpine:3.20.3 sh`. Put `config.pbtxt` at `<model>/config.pbtxt` and the model files in `<model>/<old>/`, and remove the newer version's folder: Triton serves the highest version folder. If `<old>` was exported before #194, it has no `meta.json` and Flink stops without it: before you remove the newer folder, copy `training/model/meta.json` from the MLflow run of `<old>` into `<model>/<old>/`.
3. Load and check:

   ```powershell
   curl.exe -X POST http://127.0.0.1:8000/v2/repository/models/<model>/load
   curl.exe -X POST http://127.0.0.1:8000/v2/repository/index
   ```

   Only `<old>` should be `READY`.
4. In MLflow, as `admin`, set `production` back to `<old>` and `previous` to the version before it (or remove it).
5. The next `reconcile_triton` run should pass.

## Staging test

Run before the first production deploy, with the user's OK. Staging uses `triton-staging`, the `staging/` bucket folders and the model name `staging_short_window`; production is not touched.

1. `docker compose -f compose/services/compose.triton-staging.yml --profile triton-staging up -d triton-staging`.
2. Register two versions of `staging_short_window` from real `short_window` versions (same source run and model artifact). Set `approval_status=approved` and `candidate` on the first, as `admin`. The webhook fires but the receiver refuses the name (400, logged).
3. Trigger `triton_export` with `{"model_name": "staging_short_window", "version": "1", "environment": "staging"}`. Check `deploy_model` ran, Triton serves v1, `production` is v1 and the status is `deployed`.
4. Same for v2. Check `previous` is v1 and `triton-backup/staging/staging_short_window/1/` exists.
5. Register v3 and run the export DAG for it before approving it: the export passes and `mark_deployable` refuses (expected), so nothing deploys. Log an altered copy of its export (change a value in `expected/sample.parquet`) and point `triton_export_path` and `triton_export_sha256` at the copy. Set `approved` and `candidate`, and trigger `triton_export` for v3 again (the export reuses its result). Expected: the health check fails, Triton serves v2 again, the aliases are as after step 4, and the alert email arrives.
6. `docker compose -f compose/services/compose.triton-staging.yml --profile triton-staging stop triton-staging`.

### Record

| Date | Steps | Result |
|---|---|---|
| 2026-12-07 | 1 | `triton-staging` ready on 8020 with an empty index. |
| 2026-12-07 | 2 | v1–v3 of a synthetic test model (see notes), approved as `admin`. |
| 2026-12-07 | 3 | v1 deployed: Triton serves v1, `production`=1, status `deployed`. |
| 2026-12-07 | 4 | v2 deployed: only v2 `READY` (v1 unloaded), `production`=2, `previous`=1, `triton-backup/staging/staging_short_window/1/` holds v1. A probe sending a request every 0.1 s got 200 throughout and switched from v1 to v2 answers. After a restart, Triton reloaded v2 by itself. |
| 2026-12-07 | 5 | v3 unapproved: export passed, `mark_deployable` refused ("no approval_status tag"), no deploy. v3 altered and approved: health check failed ("max diff 0.5 > atol 1e-05"), Triton serves v2 again, v3's folder removed, `production`=2, `previous`=1, `candidate` still on v3, status still `deployable`. Probe got 200 throughout. |
| 2026-12-07 | 6 | `triton-staging` stopped. |

Notes on the 2026-12-07 run:

- The shared MLflow had no `short_window` versions, so the test model was a small XGBoost classifier trained on synthetic data (8 `feat_*` columns, 4 classes) and logged with its test Parquet as `dataset_uri`. v1–v3 share one run.
- The alert email was not checked: SMTP held placeholders. The alert path was checked by the log line `Could not send the deploy alert for staging_short_window`.
- The MLflow webhook was not created (`mlflow-webhook-init` not run), so the receiver's 400 for staging names was not seen. Deploys were started from `triton_export`.
- The deployer upserted an existing object in `triton-models` and `triton-backup` (bytes unchanged). Upload without the UPDATE policy was not tried on the shared project.
- `triton-models` and `triton-backup` keep Supabase's default 50 MB per-file limit, so a larger model file fails at upload.

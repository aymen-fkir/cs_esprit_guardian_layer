# Supabase Database & Storage RBAC Architecture (`cs_esprit_guardian_layer`)

## Overview

This document details the credential provisioning, PostgreSQL Role-Based Access Control (RBAC), Supabase Storage bucket security policies, and automated verification suite implemented for `cs_esprit_guardian_layer`. The architecture enforces strict least-privilege isolation across pipeline services, isolates MLflow metadata inside its own schema, and protects versioned datasets and artifacts from in-place overwrites.

---

## 1. Service Roles & Responsibility Matrix

Dedicated, non-superuser PostgreSQL roles separate database and storage access by service responsibility:

| Role | Service / Component | Database Scope | Storage Bucket Scope |
| --- | --- | --- | --- |
| `mlflow_user` | MLflow Tracking Server | Full ownership/DML inside `mlflow` schema | `mlflow-artifacts`: Read / Append-only (`SELECT`, `INSERT`) |
| `training_writer` | Model Training Job | Writes `public.model_feature_sources` | `mlflow-artifacts`: Read-only (`SELECT`)<br>

<br>`datasets`: Read / Append-only (`SELECT`, `INSERT`)<br>

<br>`triton-models`: Full (`SELECT`, `INSERT`, `UPDATE`)<br>

<br>`triton-backup`: Full (`SELECT`, `INSERT`, `UPDATE`) |
| `inference_writer` | Triton Inference Service | Writes `public.model_outputs` | `triton-models`: Read-only (`SELECT`); unchanged by #145 |
| `authenticated`, deployer Auth user only (#145) | Triton deploy (`deploy_model` DAG), through the Storage API | None | `triton-models`, `triton-backup`: `SELECT`, `INSERT`, `UPDATE`, only for `auth.uid()` = the deployer's id |
| `reader` | Streamlit Dashboard / Read Clients | Read-only (`SELECT`) on `public` tables | `mlflow-artifacts`: Read-only restricted to `plots/%` and `%/plots/%` |
| `raw_data_writer` | Ingestion Pipeline | Writes raw telemetry tables | Schema `USAGE` only (no object access) |
| `processed_writer` | Stream / Batch Processor | Writes processed telemetry tables | Schema `USAGE` only (no object access) |
| `transform_writer` | Feature Engineering Pipeline | Writes transformed feature tables | Schema `USAGE` only (no object access) |
| `schema_owner` | Migrations / DDL Management | Owns `public` schema objects | Admin / DDL scope |

---

## 2. Automated Credential Provisioning

Database credentials are generated locally via `scripts/generate_db_secrets.sh` using 256-bit (`openssl rand -hex 32`) cryptographic secrets.

### Key Behavior

* **Directory & File Permissions:** Creates `secrets/` with mode `0700` and writes individual secret files (`PASSWORD_<ROLE>.txt`) with mode `0600`.
* **Managed Roles:** Generates and exports credentials for `reader`, `raw_data_writer`, `processed_writer`, `transform_writer`, `inference_writer`, `training_writer`, `schema_owner`, and `mlflow_user`.
* **Usage:** Source the script before running bootstrap SQL scripts so environment variables remain exported in the active shell:
```bash
source scripts/generate_db_secrets.sh

```



---

## 3. Storage Bucket Access Control (`supabase_bucket_config/bucket_access.sql`)

### Architectural Rules

1. **Explicit Schema & Table Grants:** Because PostgreSQL evaluates schema and table privileges *before* Row-Level Security (RLS) policies, roles are explicitly granted `USAGE` on schema `storage`, `SELECT` on `storage.buckets`, and minimum required DML privileges (`SELECT`, `INSERT`, `UPDATE`) on `storage.objects`.
2. **Append-Only Immutability:** `UPDATE` grants and `FOR UPDATE` RLS policies are omitted on `mlflow-artifacts` (for `mlflow_user`) and `datasets` (for `training_writer`) so historical runs and dataset snapshots cannot be overwritten in place.
3. **Path-Scoped Visualization Access:** The `reader` role (used by Streamlit) can only read objects under `plots/%` or `%/plots/%` inside `mlflow-artifacts`, preventing exposure of serialized model binaries or raw run artifacts.
4. **One Auth User for the Triton Deploy (#145):** The deploy logs in to the Storage API as a dedicated Supabase Auth user (email in `triton_deploy.supabase_user_email`, password in `secrets/supabase_deploy_password.txt`), so its requests carry that user's JWT and RLS applies. Its six policies match `auth.uid()` against the user's id; replace `<deployer-uuid>` in a copy of the file before applying (left as is, the `::uuid` cast fails and the whole transaction rolls back). Uploads are upserts, which need `SELECT`, `INSERT` and `UPDATE`. No `DELETE`. Steps in `docs/triton-deploy.md`.
5. **Idempotent Execution:** Policies are dropped (`DROP POLICY IF EXISTS`) and recreated inside a single `BEGIN ... COMMIT` transaction. (On initial runs, PostgreSQL emits harmless `NOTICE: policy ... does not exist, skipping` messages prior to creating each policy.)

### Summary of Active `storage.objects` Policies

| Policy Name | Target Role | Command | Bucket & Path Filter |
| --- | --- | --- | --- |
| `mlflow_select_artifacts` | `mlflow_user` | `SELECT` | `bucket_id = 'mlflow-artifacts'` |
| `mlflow_insert_artifacts` | `mlflow_user` | `INSERT` | `bucket_id = 'mlflow-artifacts'` |
| `training_writer_select_artifacts` | `training_writer` | `SELECT` | `bucket_id = 'mlflow-artifacts'` |
| `training_writer_select_datasets` | `training_writer` | `SELECT` | `bucket_id = 'datasets'` |
| `training_writer_insert_datasets` | `training_writer` | `INSERT` | `bucket_id = 'datasets'` |
| `training_writer_select_triton_models` | `training_writer` | `SELECT` | `bucket_id = 'triton-models'` |
| `training_writer_insert_triton_models` | `training_writer` | `INSERT` | `bucket_id = 'triton-models'` |
| `training_writer_update_triton_models` | `training_writer` | `UPDATE` | `bucket_id = 'triton-models'` |
| `training_writer_select_triton_backup` | `training_writer` | `SELECT` | `bucket_id = 'triton-backup'` |
| `training_writer_insert_triton_backup` | `training_writer` | `INSERT` | `bucket_id = 'triton-backup'` |
| `training_writer_update_triton_backup` | `training_writer` | `UPDATE` | `bucket_id = 'triton-backup'` |
| `inference_writer_select_models` | `inference_writer` | `SELECT` | `bucket_id = 'triton-models'` |
| `triton_deployer_select_models` | `authenticated` | `SELECT` | `auth.uid() = '<deployer-uuid>' AND bucket_id = 'triton-models'` |
| `triton_deployer_insert_models` | `authenticated` | `INSERT` | same |
| `triton_deployer_update_models` | `authenticated` | `UPDATE` | same (`USING` and `WITH CHECK`) |
| `triton_deployer_select_backup` | `authenticated` | `SELECT` | `auth.uid() = '<deployer-uuid>' AND bucket_id = 'triton-backup'` |
| `triton_deployer_insert_backup` | `authenticated` | `INSERT` | same |
| `triton_deployer_update_backup` | `authenticated` | `UPDATE` | same (`USING` and `WITH CHECK`) |
| `reader_select_mlflow_plots` | `reader` | `SELECT` | `bucket_id = 'mlflow-artifacts' AND (name LIKE 'plots/%' OR name LIKE '%/plots/%')` |

---

## 4. Verification & Integration Test Suite (`tests/supabase/`)

Two `pytest` modules validate both positive access and negative isolation against live PostgreSQL RLS rules using `SET LOCAL ROLE <role>` inside rolled-back transactions:

* **`tests/supabase/test_bucket_access_rls.py` (Negative / Denial Tests):**
* Asserts that `mlflow_user`, `inference_writer`, and `reader` receive `0` rows when querying forbidden buckets or non-plot paths in `mlflow-artifacts`.
* Asserts that unauthorized `INSERT` operations raise `psycopg.Error` (RLS violation or `InsufficientPrivilege`).


* **`tests/supabase/test_bucket_access_allowed.py` (Positive / Functional Tests):**
* Verifies that `mlflow_user`, `training_writer`, `inference_writer`, and `reader` can `SELECT`, `INSERT`, and `UPDATE` within their permitted buckets and prefixes.
* Generates unique UUID-suffixed object keys per test execution to avoid `UniqueViolation` collisions against `storage.objects (bucket_id, name)`.



### Running the Test Suite

```bash
export DATABASE_URL="postgresql://postgres:<password>@<host>:<port>/postgres"
uv run pytest tests/supabase/

```

---

## 5. Operational Notes & Troubleshooting

* **`permission denied for schema storage`:** Occurs if `GRANT USAGE ON SCHEMA storage` has not been applied to the target service roles; RLS policies will not evaluate until schema traversal and base table privileges are granted.
* **`role "<name>" does not exist` during `bucket_access.sql`:** Ensure the role bootstrap script (`01_create_users_supa_base.sql`) runs before `bucket_access.sql`, as PostgreSQL validates `TO <role>` targets immediately when executing `CREATE POLICY`.
* **`UniqueViolation` in `storage.objects`:** `storage.objects` enforces uniqueness on `(bucket_id, name)`. Integration tests that insert objects must generate unique keys per test run and run inside rolled-back transactions.
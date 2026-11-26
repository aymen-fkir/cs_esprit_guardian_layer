# Guardian Layer — Supabase RBAC, Row-Level Security & Alembic Migration Guide

This document describes the database access control model, external SQL migration layout, credential management strategy, connection strategy, and verification procedures for the **Guardian Layer** (`cs_esprit_guardian_layer`) on Supabase PostgreSQL.

---

## 1. Architecture Overview

Access to pipeline and metadata tables in the `public` schema is enforced at the PostgreSQL layer using:

- **Least-privileged database roles** (7 roles) mapped to specific pipeline stages, consumers, and schema administration.
- **Table ownership and explicit grants** on tables, sequences, and default privileges.
- **Row-Level Security (RLS)** enabled on pipeline and metadata tables with explicit `SELECT` and `INSERT` policies per role.
- **Alembic migrations** that load modular `.sql` files via `op.execute(...)` using paths anchored to `__file__`.
- **Out-of-band role bootstrap** using standalone `psql` scripts.
- **External credential management** using cryptographically generated passwords, stored individually outside the repository and injected through environment variables.

The database provisioning workflow is deliberately separated into two stages:

1. **Bootstrap:** Create PostgreSQL roles and assign their credentials.
2. **Migration:** Apply schema permissions, ownership, and RLS policies through Alembic.

This prevents credentials and role provisioning from being coupled to application schema migrations.

---

## 2. Role Model & Access Matrix

### Dedicated Roles

| Role | Purpose | Typical Connection |
| --- | --- | --- |
| `schema_owner` | Owns schema/pipeline objects, runs Alembic migrations (`alembic upgrade head` / `downgrade`), inserts schema snapshots | Direct or Pooler Session mode (port `5432`) |
| `reader` | Read-only consumer across tables (`SELECT` on existing/future tables & sequences) | Pooler (`reader.<project-ref>`) |
| `raw_data_writer` | Ingests raw telemetry (`SELECT`, `INSERT` on `raw_readings` + sequence `USAGE, UPDATE`) | Pooler (`raw_data_writer.<project-ref>`) |
| `processed_writer` | Reads `raw_readings`, writes `processed_readings` (`INSERT` + sequence `USAGE, UPDATE`) | Pooler (`processed_writer.<project-ref>`) |
| `transform_writer` | Reads `processed_readings`, writes `transformed_windows` (`INSERT` + sequence `USAGE, UPDATE`) | Pooler (`transform_writer.<project-ref>`) |
| `inference_writer` | Reads `transformed_windows`, writes `model_outputs` (`INSERT` + sequence `USAGE, UPDATE`) | Pooler (`inference_writer.<project-ref>`) |
| `training_writer` | Writes `model_feature_sources` (`INSERT` + sequence `USAGE, UPDATE` when present) | Pooler (`training_writer.<project-ref>`) |

### Target Tables in `public`

- `raw_readings`
- `processed_readings`
- `transformed_windows`
- `model_outputs`
- `model_feature_sources` (guarded with `to_regclass(...)` when optional/staged)
- `schema_snapshots` (guarded with `to_regclass(...)` when optional/staged)
- `alembic_version` (owned by `schema_owner`)

---

## 3. Repository & Migration Layout

```text
cs_esprit_guardian_layer/
├── scripts/
│   ├── generate_db_secrets.sh
│   └── 01_create_users_supa_base.sql
│
├── secrets/                  # Located outside the repository
│   ├── PASSWORD_READER.txt
│   ├── PASSWORD_RAW_DATA_WRITER.txt
│   ├── PASSWORD_PROCESSED_WRITER.txt
│   ├── PASSWORD_TRANSFORM_WRITER.txt
│   ├── PASSWORD_INFERENCE_WRITER.txt
│   ├── PASSWORD_TRAINING_WRITER.txt
│   └── PASSWORD_SCHEMA_OWNER.txt
│
├── migrations/
│   ├── alembic.ini
│   ├── env.py
│   ├── README
│   ├── script.py.mako
│   ├── sql/
│   │   ├── grant_access.sql
│   │   ├── rls_policies.sql
│   │   ├── rls_policies_down.sql
│   │   └── grant_access_down.sql
│   └── versions/
│       └── <rev>_guardian_layer_grants_and_rls.py
│
└── .gitignore
```

**Note:** The `secrets/` directory is located at `../secrets/` relative to the repository root. It is deliberately kept outside the Git repository.

### 3.1 Credential Generation

The `scripts/generate_db_secrets.sh` script generates unique cryptographically secure passwords for all seven PostgreSQL roles.

Password generation uses:

```bash
openssl rand -hex 32
```

Each generated password contains 64 hexadecimal characters.

The script:

1. Creates the external `../secrets/` directory if it does not exist.
2. Generates a unique password for each database role.
3. Saves each password in its corresponding `.txt` file.
4. Restricts the secrets directory permissions to `700`.
5. Restricts individual password files to `600`.
6. Exports each password as an environment variable.

Environment variable mapping:

| PostgreSQL Role | Environment Variable | Secret File |
| --- | --- | --- |
| `reader` | `PASSWORD_READER` | `PASSWORD_READER.txt` |
| `raw_data_writer` | `PASSWORD_RAW_DATA_WRITER` | `PASSWORD_RAW_DATA_WRITER.txt` |
| `processed_writer` | `PASSWORD_PROCESSED_WRITER` | `PASSWORD_PROCESSED_WRITER.txt` |
| `transform_writer` | `PASSWORD_TRANSFORM_WRITER` | `PASSWORD_TRANSFORM_WRITER.txt` |
| `inference_writer` | `PASSWORD_INFERENCE_WRITER` | `PASSWORD_INFERENCE_WRITER.txt` |
| `training_writer` | `PASSWORD_TRAINING_WRITER` | `PASSWORD_TRAINING_WRITER.txt` |
| `schema_owner` | `PASSWORD_SCHEMA_OWNER` | `PASSWORD_SCHEMA_OWNER.txt` |

Generate and export credentials from the repository root:

```bash
source scripts/generate_db_secrets.sh
```

**Important:** The script generates new passwords every time it runs. Existing files are overwritten. Do not regenerate credentials against an existing deployment unless you intend to rotate all seven database passwords.

The generated environment variables are available in the current shell and its child processes.

### 3.2 Git Security

Ensure the following entries exist in `.gitignore`:

```gitignore
# Database credentials and secrets
/secrets/
*.secret
```

Never commit generated credentials, `.env` files containing production passwords, or database connection strings.

---

## 4. Bootstrap, Migration & Rollback Workflow

### Step 1: Generate Database Credentials

From the repository root:

```bash
source scripts/generate_db_secrets.sh
```

Verify that all credentials are exported without displaying their values:

```bash
for var in \
    PASSWORD_READER \
    PASSWORD_RAW_DATA_WRITER \
    PASSWORD_PROCESSED_WRITER \
    PASSWORD_TRANSFORM_WRITER \
    PASSWORD_INFERENCE_WRITER \
    PASSWORD_TRAINING_WRITER \
    PASSWORD_SCHEMA_OWNER
do
    if [[ -n "${!var:-}" ]]; then
        echo "[OK] $var"
    else
        echo "[MISSING] $var"
    fi
done
```

### Step 2: Bootstrap PostgreSQL Roles

Execute the standalone SQL script using a privileged Supabase PostgreSQL connection.

```bash
psql "$DATABASE_URL" \
    -v ON_ERROR_STOP=1 \
    -f scripts/01_create_users_supa_base.sql
```

The SQL script uses PostgreSQL `psql` functionality:

- `\getenv` retrieves passwords from exported environment variables.
- `\if` validates that the required variables exist.
- `format()` safely constructs role creation or update statements.
- `\gexec` executes the generated SQL statements.

For every role:

- If the role does not exist, it is created with `LOGIN`.
- If the role already exists, its password and login attribute are updated.

Role membership is then granted to `postgres`.

**Important:** This script must be executed through `psql`. It cannot be executed directly through the Supabase Dashboard SQL Editor or through Alembic's `op.execute()`, because `\getenv`, `\gexec`, and other backslash commands are `psql` meta-commands rather than PostgreSQL SQL statements.

The bootstrap script is separate from Alembic migrations because role creation and credential provisioning are administrative operations.

### Step 3: Generate & Apply Alembic Migrations

Run commands from the repository root (`cs_esprit_guardian_layer`) using the `schema_owner` connection string.

Create a revision if it has not already been created:

```bash
uv run alembic -c migrations/alembic.ini revision \
    -m "guardian_layer_grants_and_rls"
```

Inspect the migration graph and current state:

```bash
uv run alembic -c migrations/alembic.ini heads

uv run alembic -c migrations/alembic.ini current
```

Apply migrations:

```bash
uv run alembic -c migrations/alembic.ini upgrade head
```

If a target database already has the exact grants and policies applied, use:

```bash
uv run alembic -c migrations/alembic.ini stamp head
```

instead of re-running `upgrade`.

### Step 4: Roll Back (`downgrade`)

To roll back the latest migration as `schema_owner`:

```bash
uv run alembic -c migrations/alembic.ini downgrade -1
```

`downgrade()` runs:

1. `rls_policies_down.sql` first, dropping policies and disabling RLS.
2. `grant_access_down.sql` afterward, revoking table, sequence, default, and schema grants.

---

## 5. Alembic SQL Integration

### Loading External SQL Files

Anchor paths to `__file__` so the migration resolves `migrations/sql/` regardless of working directory or `-c migrations/alembic.ini`:

```python
from pathlib import Path
from alembic import op

revision = "<generated_revision_id>"
down_revision = "<previous_revision_id>"
branch_labels = None
depends_on = None

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def _read_sql(filename: str) -> str:
    return (SQL_DIR / filename).read_text(encoding="utf-8")


def upgrade() -> None:
    op.execute(_read_sql("grant_access.sql"))
    op.execute(_read_sql("rls_policies.sql"))


def downgrade() -> None:
    op.execute(_read_sql("rls_policies_down.sql"))
    op.execute(_read_sql("grant_access_down.sql"))
```

### SQL File Rules

- Do not include `BEGIN` / `COMMIT` or `psql` backslash meta-commands (`\du`, `\dt`, `\i`, `\gexec`, `\getenv`) inside SQL files executed via `op.execute(...)`.
- Guard optional tables and sequences with `to_regclass(...) IS NOT NULL` so migrations succeed across incremental schema states.
- Drop existing policies on target tables before recreating them so `upgrade()` is idempotent.
- Keep role creation and password management outside Alembic migrations.
- Use Alembic for schema-level permissions, object ownership, and RLS policies.

---

## 6. Connection & Pooling Guidelines

- **Direct vs. Pooler:** Use direct connections or Session-mode pooler connections (port `5432`) for `schema_owner` migrations and session-dependent tasks; use the Supabase connection pooler for microservice traffic according to concurrency and IPv6/network constraints.
- **Pooler username format:** When connecting via the pooler, format the username as `<role>.<project-ref>` (for example, `reader.<project-ref>` or `inference_writer.<project-ref>`). On direct connections, use `<role>`.
- **Transaction mode & prepared statements:** In transaction-mode pooling (port `6543`), backend connections are reassigned between transactions. Disable client/server prepared statements or statement caches in drivers/ORMs if using transaction mode, or use Session mode (port `5432`) when prepared statements or session state are required.
- **Credential isolation:** Each service must receive only the credentials associated with its database role. Do not distribute the administrative `DATABASE_URL` to application services.

---

## 7. Verification & Troubleshooting

### 7.1 Connection & Privilege Smoke Checks

Verify connection identity, database, and schema:

```bash
psql "$ROLE_DATABASE_URL" \
    -c "SELECT current_user, session_user, current_database(), current_schema(), version();"
```

Verify read access for `reader`:

```bash
psql "$READER_DATABASE_URL" \
    -c "SELECT current_user, count(*) FROM public.raw_readings;"
```

Verify write denial for `reader` (must fail with a permission/RLS error):

```bash
psql "$READER_DATABASE_URL" \
    -c "BEGIN; INSERT INTO public.model_outputs DEFAULT VALUES; ROLLBACK;"
```

### 7.2 Inspect RLS Policies, Table RLS State, and Roles

```bash
psql "$SCHEMA_OWNER_DATABASE_URL" \
    -c "SELECT tablename, policyname, cmd, roles FROM pg_policies WHERE schemaname = 'public' ORDER BY tablename, policyname;"

psql "$SCHEMA_OWNER_DATABASE_URL" \
    -c "SELECT tablename, rowsecurity FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename;"

psql "$SCHEMA_OWNER_DATABASE_URL" -c "\du"
```

### 7.3 Verify Generated Secrets

Check that the expected secret files exist:

```bash
ls -la ../secrets/
```

Verify file permissions:

```bash
stat -c '%a %n' ../secrets/*.txt
```

Expected permissions:

- Directory: `700`
- Password files: `600`

Check that environment variables are available without displaying their values:

```bash
for var in \
    PASSWORD_READER \
    PASSWORD_RAW_DATA_WRITER \
    PASSWORD_PROCESSED_WRITER \
    PASSWORD_TRANSFORM_WRITER \
    PASSWORD_INFERENCE_WRITER \
    PASSWORD_TRAINING_WRITER \
    PASSWORD_SCHEMA_OWNER
do
    [[ -n "${!var:-}" ]] && echo "[OK] $var" || echo "[MISSING] $var"
done
```

### 7.4 Common Issues & Fixes

**`bash: scripts/generate_db_secrets.sh: No such file or directory`**

Check your current working directory. The command assumes execution from the repository root.

If already inside `scripts/`, use:

```bash
source generate_db_secrets.sh
```

**`syntax error at or near ":"`**

The SQL variables were not substituted correctly.

Check:

- The SQL script is executed using `psql`.
- The environment variables are exported in the same shell.
- The SQL file uses `\getenv` before referencing the variables.
- Variable references use `:'variable_name'`.

**`invalid command \gexec`**

Ensure `\gexec` is on its own line, without a trailing semicolon.

**Missing environment variables**

Source the generation script before executing `psql`:

```bash
source scripts/generate_db_secrets.sh
```

**`FAILED: Path doesn't exist: migrations` or `No 'script_location' key found`**

Run Alembic from the repository root with `-c migrations/alembic.ini`, and verify `script_location` in `migrations/alembic.ini` matches your directory layout.

**`role "<role>" cannot be dropped because some objects depend on it`**

Check `information_schema.role_table_grants`, `pg_default_acl`, and object ownership (`pg_class.relowner`), revoke remaining privileges (including on `public.alembic_version` or default sequence ACLs), run `REASSIGN OWNED BY ...` / `DROP OWNED BY ...` if needed, and then drop the role.

**Permission errors during `upgrade` or `downgrade`**

Confirm the Alembic database connection uses `schema_owner` rather than a restricted service role. Also verify that the role has the required ownership and schema privileges.

---

## 8. Security Considerations

1. Generate unique passwords for every PostgreSQL role.
2. Never hardcode credentials in SQL files, Python source code, Dockerfiles, or Git-tracked configuration.
3. Keep the `secrets/` directory outside the repository.
4. Restrict access to secret files using filesystem permissions (`700` for directories and `600` for files).
5. Do not print passwords in CI/CD logs or application logs.
6. Do not regenerate credentials without coordinating password rotation with the corresponding services.
7. Use a dedicated secret manager such as HashiCorp Vault for production credential distribution.
8. Prefer SCRAM-SHA-256 password authentication where supported and configured.
9. Keep administrative credentials separate from service credentials.
10. Grant each service only the minimum database permissions it requires.

---

## 9. Final Provisioning Workflow

The complete provisioning process is:

```text
                Credential Generation
                         |
                         v
             generate_db_secrets.sh
                         |
                         v
              ../secrets/*.txt
                         |
                         v
              Export PASSWORD_* vars
                         |
                         v
               psql Bootstrap Script
                         |
                         v
             PostgreSQL Roles Created
                         |
                         v
                Alembic Migrations
                         |
              +----------+----------+
              |                     |
              v                     v
         Table Grants           RLS Policies
              |                     |
              +----------+----------+
                         |
                         v
                Database Ready
                         |
                         v
                Service Connections
```

**Separation of responsibilities:**

| Component | Responsibility |
| --- | --- |
| `generate_db_secrets.sh` | Generate and export database passwords |
| `../secrets/` | Store individual database credentials |
| `01_create_users_supa_base.sql` | Create/update PostgreSQL roles and assign passwords |
| `grant_access.sql` | Manage schema, table, sequence, and default privileges |
| `rls_policies.sql` | Configure row-level access policies |
| Alembic | Version, apply, and roll back database permission migrations |
| Guardian Layer services | Connect using their dedicated database roles |
-- =============================================================================
-- 01_create_users_supa_base.sql
-- Create/update PostgreSQL service roles with injected passwords.
-- Requires: psql + exported PASSWORD_* environment variables.
-- =============================================================================

\set ON_ERROR_STOP on

-- -----------------------------------------------------------------------------
-- 1. Load passwords from environment
-- -----------------------------------------------------------------------------

\getenv password_reader PASSWORD_READER
\getenv password_raw_data_writer PASSWORD_RAW_DATA_WRITER
\getenv password_processed_writer PASSWORD_PROCESSED_WRITER
\getenv password_transform_writer PASSWORD_TRANSFORM_WRITER
\getenv password_inference_writer PASSWORD_INFERENCE_WRITER
\getenv password_training_writer PASSWORD_TRAINING_WRITER
\getenv password_schema_owner PASSWORD_SCHEMA_OWNER
\getenv password_mlflow_user PASSWORD_MLFLOW_USER

-- -----------------------------------------------------------------------------
-- 2. Validate that all passwords are available
-- -----------------------------------------------------------------------------

\if :{?password_reader}
\else
    \echo 'ERROR: PASSWORD_READER is missing'
    \quit 1
\endif

\if :{?password_raw_data_writer}
\else
    \echo 'ERROR: PASSWORD_RAW_DATA_WRITER is missing'
    \quit 1
\endif

\if :{?password_processed_writer}
\else
    \echo 'ERROR: PASSWORD_PROCESSED_WRITER is missing'
    \quit 1
\endif

\if :{?password_transform_writer}
\else
    \echo 'ERROR: PASSWORD_TRANSFORM_WRITER is missing'
    \quit 1
\endif

\if :{?password_inference_writer}
\else
    \echo 'ERROR: PASSWORD_INFERENCE_WRITER is missing'
    \quit 1
\endif

\if :{?password_training_writer}
\else
    \echo 'ERROR: PASSWORD_TRAINING_WRITER is missing'
    \quit 1
\endif

\if :{?password_schema_owner}
\else
    \echo 'ERROR: PASSWORD_SCHEMA_OWNER is missing'
    \quit 1
\endif

\if :{?password_mlflow_user}
\else
    \echo 'ERROR: PASSWORD_MLFLOW_USER is missing'
    \quit 1
\endif

-- -----------------------------------------------------------------------------
-- 3. Create/update roles
-- -----------------------------------------------------------------------------

BEGIN;

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'reader')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'reader',
    :'password_reader'
)
\gexec

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'raw_data_writer')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'raw_data_writer',
    :'password_raw_data_writer'
)
\gexec

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'processed_writer')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'processed_writer',
    :'password_processed_writer'
)
\gexec

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'transform_writer')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'transform_writer',
    :'password_transform_writer'
)
\gexec

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'inference_writer')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'inference_writer',
    :'password_inference_writer'
)
\gexec

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'training_writer')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'training_writer',
    :'password_training_writer'
)
\gexec

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'schema_owner')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'schema_owner',
    :'password_schema_owner'
)
\gexec

SELECT format(
    CASE
        WHEN EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mlflow_user')
        THEN 'ALTER ROLE %I WITH LOGIN PASSWORD %L'
        ELSE 'CREATE ROLE %I WITH LOGIN PASSWORD %L'
    END,
    'mlflow_user',
    :'password_mlflow_user'
)
\gexec

-- -----------------------------------------------------------------------------
-- 4. Grant role membership
-- -----------------------------------------------------------------------------

GRANT
    reader,
    raw_data_writer,
    processed_writer,
    transform_writer,
    inference_writer,
    training_writer,
    schema_owner,
    mlflow_user
TO postgres;

-- -----------------------------------------------------------------------------
-- 5. Configure isolated mlflow schema & search_path
-- -----------------------------------------------------------------------------

CREATE SCHEMA IF NOT EXISTS mlflow AUTHORIZATION mlflow_user;

ALTER ROLE mlflow_user SET search_path = mlflow;

GRANT USAGE ON SCHEMA mlflow TO reader;

ALTER DEFAULT PRIVILEGES FOR ROLE mlflow_user IN SCHEMA mlflow
    GRANT SELECT ON TABLES TO reader;

ALTER DEFAULT PRIVILEGES FOR ROLE mlflow_user IN SCHEMA mlflow
    GRANT SELECT ON SEQUENCES TO reader;

COMMIT;

\echo 'SUCCESS: All PostgreSQL service roles and mlflow schema configured.'
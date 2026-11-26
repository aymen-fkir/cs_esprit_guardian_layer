#!/bin/sh
# Creates what the MLflow server needs in Postgres (#138): the login role `mlflow` and
# two databases it owns, `mlflow` (runs, models, tags) and `mlflow_auth` (users and
# permissions). Safe to run on every `docker compose up`: existing objects are kept and
# the role's password is reset to the current secret.
set -eu

read_secret() {
  secret_file="$1"
  if [ ! -f "$secret_file" ]; then
    echo "ERROR: missing Docker secret $secret_file" >&2
    exit 1
  fi

  # tr drops CR too, so a secret file saved on Windows works
  secret_value="$(tr -d '\r\n' < "$secret_file")"
  if [ -z "$secret_value" ]; then
    echo "ERROR: $secret_file must contain a non-empty password." >&2
    exit 1
  fi
  printf '%s' "$secret_value"
}

POSTGRES_PASSWORD="$(read_secret /run/secrets/postgres_password)"
MLFLOW_DB_PASSWORD="$(read_secret /run/secrets/mlflow_db_password)"
export PGPASSWORD="$POSTGRES_PASSWORD"
export MLFLOW_DB_PASSWORD

psql --host postgres --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  --set=ON_ERROR_STOP=1 \
  --set=mlflow_user="$MLFLOW_DB_USER" \
  --set=tracking_db="$MLFLOW_DB_NAME" \
  --set=auth_db="$MLFLOW_AUTH_DB_NAME" <<'SQL'
\getenv mlflow_password MLFLOW_DB_PASSWORD
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'mlflow_user', :'mlflow_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'mlflow_user')
\gexec

ALTER ROLE :"mlflow_user" WITH LOGIN PASSWORD :'mlflow_password'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;

-- CREATE DATABASE cannot run inside a function or DO block, so \gexec runs the
-- generated statement only when the database is missing
SELECT format('CREATE DATABASE %I OWNER %I', :'tracking_db', :'mlflow_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'tracking_db')
\gexec

SELECT format('CREATE DATABASE %I OWNER %I', :'auth_db', :'mlflow_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'auth_db')
\gexec
SQL

echo "MLflow role and databases are ready."

#!/bin/sh
set -eu

read_secret() {
  secret_file="$1"
  if [ ! -f "$secret_file" ]; then
    echo "ERROR: missing Docker secret $secret_file" >&2
    exit 1
  fi

  secret_value="$(tr -d '\r\n' < "$secret_file")"
  if [ -z "$secret_value" ]; then
    echo "ERROR: $secret_file must contain a non-empty password." >&2
    exit 1
  fi
  printf '%s' "$secret_value"
}

POSTGRES_PASSWORD="$(read_secret /run/secrets/postgres_password)"
POSTGRES_GRAFANA_PASSWORD="$(read_secret /run/secrets/postgres_grafana_password)"
if [ "$POSTGRES_USER" = "$POSTGRES_GRAFANA_USER" ]; then
  echo "ERROR: POSTGRES_GRAFANA_USER must differ from POSTGRES_USER." >&2
  exit 1
fi
export PGPASSWORD="$POSTGRES_PASSWORD"
export POSTGRES_GRAFANA_PASSWORD

psql --host postgres --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  --set=ON_ERROR_STOP=1 \
  --set=reader_user="$POSTGRES_GRAFANA_USER" \
  --set=database="$POSTGRES_DB" \
  --set=owner="$POSTGRES_USER" <<'SQL'
\getenv reader_password POSTGRES_GRAFANA_PASSWORD
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'reader_user', :'reader_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'reader_user')
\gexec

ALTER ROLE :"reader_user" WITH LOGIN PASSWORD :'reader_password'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS;
ALTER ROLE :"reader_user" SET default_transaction_read_only = on;
GRANT CONNECT ON DATABASE :"database" TO :"reader_user";
GRANT USAGE ON SCHEMA public TO :"reader_user";
REVOKE SELECT ON ALL TABLES IN SCHEMA public FROM :"reader_user";
ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA public
  REVOKE SELECT ON TABLES FROM :"reader_user";
GRANT SELECT ON TABLE public.processed_readings, public.model_outputs TO :"reader_user";
SQL

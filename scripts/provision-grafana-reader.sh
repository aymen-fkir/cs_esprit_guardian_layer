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

DROP TABLE IF EXISTS public.raw_readings CASCADE;

CREATE TABLE IF NOT EXISTS public.processed_readings (
  id BIGSERIAL PRIMARY KEY,
  reading_id VARCHAR(255),
  sensor_id VARCHAR(255) NOT NULL,
  cluster_id VARCHAR(255),
  timestamp TIMESTAMPTZ NOT NULL,
  value DOUBLE PRECISION NOT NULL,
  unit VARCHAR(64) NOT NULL,
  metadata JSONB,
  quality_flags JSONB,
  processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT uq_processed_readings_reading_id UNIQUE (reading_id)
);
ALTER TABLE public.processed_readings
  DROP COLUMN IF EXISTS raw_reading_id,
  ADD COLUMN IF NOT EXISTS reading_id VARCHAR(255);
CREATE UNIQUE INDEX IF NOT EXISTS uq_processed_readings_reading_id_idx
  ON public.processed_readings (reading_id);
CREATE INDEX IF NOT EXISTS ix_processed_readings_reading_id
  ON public.processed_readings (reading_id);
CREATE INDEX IF NOT EXISTS ix_processed_readings_sensor_timestamp
  ON public.processed_readings (sensor_id, timestamp);

CREATE TABLE IF NOT EXISTS public.transformed_windows (
  id BIGSERIAL PRIMARY KEY,
  sensor_id VARCHAR(255) NOT NULL,
  window_start TIMESTAMPTZ NOT NULL,
  window_end TIMESTAMPTZ NOT NULL,
  features JSONB NOT NULL,
  transformed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT uq_transformed_windows_sensor_end UNIQUE (sensor_id, window_end)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_transformed_windows_sensor_end_idx
  ON public.transformed_windows (sensor_id, window_end);
CREATE INDEX IF NOT EXISTS ix_transformed_windows_sensor_end
  ON public.transformed_windows (sensor_id, window_end);

CREATE TABLE IF NOT EXISTS public.model_outputs (
  id BIGSERIAL PRIMARY KEY,
  transformed_window_id BIGINT REFERENCES public.transformed_windows (id),
  sensor_id VARCHAR(255) NOT NULL,
  window_end TIMESTAMPTZ NOT NULL,
  score DOUBLE PRECISION NOT NULL,
  is_anomaly BOOLEAN NOT NULL,
  model_name VARCHAR(255) NOT NULL DEFAULT 'short_window',
  model_version VARCHAR(64) NOT NULL,
  mlflow_run_id VARCHAR(64) NOT NULL DEFAULT 'unknown',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE public.model_outputs
  ADD COLUMN IF NOT EXISTS transformed_window_id BIGINT REFERENCES public.transformed_windows (id),
  ADD COLUMN IF NOT EXISTS model_name VARCHAR(255) NOT NULL DEFAULT 'short_window',
  ADD COLUMN IF NOT EXISTS mlflow_run_id VARCHAR(64) NOT NULL DEFAULT 'unknown';
CREATE UNIQUE INDEX IF NOT EXISTS uq_model_outputs_window_model_version_idx
  ON public.model_outputs (transformed_window_id, model_name, model_version);
CREATE INDEX IF NOT EXISTS ix_model_outputs_sensor_end
  ON public.model_outputs (sensor_id, window_end);
CREATE INDEX IF NOT EXISTS ix_model_outputs_transformed_window_id
  ON public.model_outputs (transformed_window_id);

CREATE TABLE IF NOT EXISTS public.model_feature_sources (
  id BIGSERIAL PRIMARY KEY,
  model_name VARCHAR(255) NOT NULL,
  model_version VARCHAR(64) NOT NULL,
  source_table VARCHAR(128) NOT NULL,
  feature_keys JSONB NOT NULL,
  registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT uq_model_feature_sources_model_version_table
    UNIQUE (model_name, model_version, source_table)
);

CREATE TABLE IF NOT EXISTS public.dataset_build_checkpoints (
  id BIGSERIAL PRIMARY KEY,
  horizon VARCHAR(32) NOT NULL,
  last_window_end TIMESTAMPTZ,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT uq_dataset_build_checkpoints_horizon UNIQUE (horizon)
);

CREATE TABLE IF NOT EXISTS public.dataset_build_artifacts (
  id BIGSERIAL PRIMARY KEY,
  uri VARCHAR(1024) NOT NULL,
  content_hash VARCHAR(64) NOT NULL,
  horizon VARCHAR(32) NOT NULL,
  feature_schema JSONB NOT NULL,
  label_model VARCHAR(255) NOT NULL,
  label_model_version VARCHAR(64) NOT NULL,
  row_counts_split JSONB NOT NULL,
  row_counts_class JSONB NOT NULL,
  time_start TIMESTAMPTZ NOT NULL,
  time_end TIMESTAMPTZ NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

GRANT SELECT ON TABLE
  public.processed_readings,
  public.transformed_windows,
  public.model_outputs,
  public.model_feature_sources,
  public.dataset_build_checkpoints,
  public.dataset_build_artifacts
TO :"reader_user";
GRANT SELECT ON ALL TABLES IN SCHEMA public TO :"reader_user";
ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA public
  GRANT SELECT ON TABLES TO :"reader_user";
SQL

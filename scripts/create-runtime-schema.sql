-- Guardian ORM stage tables (matches guardian_layer.storage.models).
-- Idempotent bootstrap for Compose / local Postgres.

CREATE TABLE IF NOT EXISTS public.raw_readings (
  id BIGSERIAL PRIMARY KEY,
  sensor_id VARCHAR(255) NOT NULL,
  cluster_id VARCHAR(255),
  "timestamp" TIMESTAMP WITH TIME ZONE NOT NULL,
  value DOUBLE PRECISION NOT NULL,
  unit VARCHAR(64) NOT NULL,
  metadata JSONB,
  ingested_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_raw_readings_sensor_timestamp
  ON public.raw_readings (sensor_id, "timestamp");

CREATE TABLE IF NOT EXISTS public.processed_readings (
  id BIGSERIAL PRIMARY KEY,
  sensor_id VARCHAR(255) NOT NULL,
  cluster_id VARCHAR(255),
  "timestamp" TIMESTAMP WITH TIME ZONE NOT NULL,
  value DOUBLE PRECISION NOT NULL,
  unit VARCHAR(64) NOT NULL,
  metadata JSONB,
  quality_flags JSONB,
  processed_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_processed_readings_sensor_timestamp
  ON public.processed_readings (sensor_id, "timestamp");

CREATE TABLE IF NOT EXISTS public.transformed_windows (
  id BIGSERIAL PRIMARY KEY,
  sensor_id VARCHAR(255) NOT NULL,
  window_start TIMESTAMP WITH TIME ZONE NOT NULL,
  window_end TIMESTAMP WITH TIME ZONE NOT NULL,
  features JSONB NOT NULL,
  transformed_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_transformed_windows_sensor_end
  ON public.transformed_windows (sensor_id, window_end);

CREATE TABLE IF NOT EXISTS public.model_outputs (
  id BIGSERIAL PRIMARY KEY,
  sensor_id VARCHAR(255) NOT NULL,
  window_end TIMESTAMP WITH TIME ZONE NOT NULL,
  score DOUBLE PRECISION NOT NULL,
  is_anomaly BOOLEAN NOT NULL,
  model_version VARCHAR(64) NOT NULL,
  created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_model_outputs_sensor_end
  ON public.model_outputs (sensor_id, window_end);

BEGIN;

-- 1. Create or update buckets with size and MIME type restrictions
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES
  (
    'mlflow-artifacts',
    'mlflow-artifacts',
    false,
    52428800, -- 50 MB in bytes (adjust up to global limit on paid plans)
    ARRAY[
      'application/json',
      'application/octet-stream',
      'application/x-tar',
      'application/gzip',
      'application/zip',
      'text/plain',
      'text/csv'
    ]
  ),
  (
    'datasets',
    'datasets',
    false,
    52428800, -- 50 MB in bytes (adjust up to global limit on paid plans)
    ARRAY[
      'text/csv',
      'application/json',
      'application/x-ndjson',
      'application/octet-stream',
      'application/parquet',
      'application/x-parquet',
      'application/gzip',
      'application/zip'
    ]
  ),
  (
    'triton-backup',
    'triton-backup',
    false,
    52428800, -- 50 MB in bytes (adjust up to global limit on paid plans)
    ARRAY[
      'application/octet-stream',
      'application/x-tar',
      'application/gzip',
      'application/zip',
      'application/json'
    ]
  )
ON CONFLICT (id) DO UPDATE
SET
  public = EXCLUDED.public,
  file_size_limit = EXCLUDED.file_size_limit,
  allowed_mime_types = EXCLUDED.allowed_mime_types;

-- 2. Store configurable bucket retention policies
CREATE TABLE IF NOT EXISTS public.storage_retention_policies (
  bucket_id text PRIMARY KEY REFERENCES storage.buckets(id) ON DELETE CASCADE,
  retention_days integer NOT NULL CHECK (retention_days > 0),
  enabled boolean NOT NULL DEFAULT true,
  updated_at timestamptz NOT NULL DEFAULT now()
);

INSERT INTO public.storage_retention_policies (bucket_id, retention_days, enabled)
VALUES ('triton-backup', 90, true)
ON CONFLICT (bucket_id) DO UPDATE
SET
  retention_days = EXCLUDED.retention_days,
  enabled = EXCLUDED.enabled,
  updated_at = now();

-- 3. Enforce versioned object paths on INSERT for target roles
DROP POLICY IF EXISTS "enforce_versioned_insert_artifacts_datasets" ON storage.objects;

CREATE POLICY "enforce_versioned_insert_artifacts_datasets"
ON storage.objects
FOR INSERT
TO processed_writer, inference_writer
WITH CHECK (
  bucket_id IN ('mlflow-artifacts', 'datasets')
  AND array_length(string_to_array(name, '/'), 1) >= 3
  AND (string_to_array(name, '/'))[2] ~ '^(v[0-9]+|run_[A-Za-z0-9_-]+|[0-9]{8}T[0-9]{6}Z)$'
);

COMMIT;
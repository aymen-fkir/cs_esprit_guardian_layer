BEGIN;

-- Ensure triton-models bucket exists (private by default)
INSERT INTO storage.buckets (id, name, public)
VALUES ('triton-models', 'triton-models', false)
ON CONFLICT (id) DO NOTHING;

-- ============================================================================
-- 0. Schema & Table Grants (required before RLS policies evaluate rows)
-- ============================================================================
GRANT USAGE ON SCHEMA storage TO
  mlflow_user,
  training_writer,
  inference_writer,
  reader,
  processed_writer,
  raw_data_writer,
  transform_writer;

-- Append-only on mlflow-artifacts for mlflow_user (no UPDATE grant)
GRANT SELECT, INSERT ON storage.objects TO mlflow_user;

-- Full DML on storage.objects for training_writer (RLS restricts UPDATE to
-- triton-models and triton-backup; datasets and mlflow-artifacts have no
-- UPDATE policy)
GRANT SELECT, INSERT, UPDATE ON storage.objects TO training_writer;

-- Read-only on storage.objects for inference_writer and reader (RLS filters
-- buckets and paths)
GRANT SELECT ON storage.objects TO
  inference_writer,
  reader;

-- Allow reading bucket metadata when querying storage.buckets
GRANT SELECT ON storage.buckets TO
  mlflow_user,
  training_writer,
  inference_writer,
  reader;

-- ============================================================================
-- 1. MLflow (mlflow_user): Read/Write (append-only) on mlflow-artifacts
-- ============================================================================
DROP POLICY IF EXISTS "mlflow_select_artifacts" ON storage.objects;
CREATE POLICY "mlflow_select_artifacts"
ON storage.objects
FOR SELECT
TO mlflow_user
USING (bucket_id = 'mlflow-artifacts');

DROP POLICY IF EXISTS "mlflow_insert_artifacts" ON storage.objects;
CREATE POLICY "mlflow_insert_artifacts"
ON storage.objects
FOR INSERT
TO mlflow_user
WITH CHECK (bucket_id = 'mlflow-artifacts');

-- Omit FOR UPDATE on mlflow-artifacts to prevent overwriting prior artifacts

-- ============================================================================
-- 2. Training job (training_writer): Read/Write on datasets, triton-models,
--    triton-backup; Read-only on mlflow-artifacts
-- ============================================================================
-- Read-only on mlflow-artifacts
DROP POLICY IF EXISTS "training_writer_select_artifacts" ON storage.objects;
CREATE POLICY "training_writer_select_artifacts"
ON storage.objects
FOR SELECT
TO training_writer
USING (bucket_id = 'mlflow-artifacts');

-- Read/Write (append-only) on datasets
DROP POLICY IF EXISTS "training_writer_select_datasets" ON storage.objects;
CREATE POLICY "training_writer_select_datasets"
ON storage.objects
FOR SELECT
TO training_writer
USING (bucket_id = 'datasets');

DROP POLICY IF EXISTS "training_writer_insert_datasets" ON storage.objects;
CREATE POLICY "training_writer_insert_datasets"
ON storage.objects
FOR INSERT
TO training_writer
WITH CHECK (bucket_id = 'datasets');

-- Omit FOR UPDATE on datasets to preserve versioned snapshots

-- Read/Write on triton-models
DROP POLICY IF EXISTS "training_writer_select_triton_models" ON storage.objects;
CREATE POLICY "training_writer_select_triton_models"
ON storage.objects
FOR SELECT
TO training_writer
USING (bucket_id = 'triton-models');

DROP POLICY IF EXISTS "training_writer_insert_triton_models" ON storage.objects;
CREATE POLICY "training_writer_insert_triton_models"
ON storage.objects
FOR INSERT
TO training_writer
WITH CHECK (bucket_id = 'triton-models');

DROP POLICY IF EXISTS "training_writer_update_triton_models" ON storage.objects;
CREATE POLICY "training_writer_update_triton_models"
ON storage.objects
FOR UPDATE
TO training_writer
USING (bucket_id = 'triton-models')
WITH CHECK (bucket_id = 'triton-models');

-- Read/Write on triton-backup
DROP POLICY IF EXISTS "training_writer_select_triton_backup" ON storage.objects;
CREATE POLICY "training_writer_select_triton_backup"
ON storage.objects
FOR SELECT
TO training_writer
USING (bucket_id = 'triton-backup');

DROP POLICY IF EXISTS "training_writer_insert_triton_backup" ON storage.objects;
CREATE POLICY "training_writer_insert_triton_backup"
ON storage.objects
FOR INSERT
TO training_writer
WITH CHECK (bucket_id = 'triton-backup');

DROP POLICY IF EXISTS "training_writer_update_triton_backup" ON storage.objects;
CREATE POLICY "training_writer_update_triton_backup"
ON storage.objects
FOR UPDATE
TO training_writer
USING (bucket_id = 'triton-backup')
WITH CHECK (bucket_id = 'triton-backup');

-- ============================================================================
-- 3. Inference / Triton (inference_writer): Read-only on triton-models
-- ============================================================================
DROP POLICY IF EXISTS "triton_select_models" ON storage.objects;
DROP POLICY IF EXISTS "inference_writer_select_models" ON storage.objects;
CREATE POLICY "inference_writer_select_models"
ON storage.objects
FOR SELECT
TO inference_writer
USING (bucket_id = 'triton-models');

-- ============================================================================
-- 4. Streamlit / Reader (reader): Read-only on mlflow-artifacts (plots)
-- ============================================================================
DROP POLICY IF EXISTS "reader_select_mlflow_plots" ON storage.objects;
CREATE POLICY "reader_select_mlflow_plots"
ON storage.objects
FOR SELECT
TO reader
USING (
  bucket_id = 'mlflow-artifacts'
  AND (
    name LIKE 'plots/%'
    OR name LIKE '%/plots/%'
  )
);

-- ============================================================================
-- 5. Triton deploy (#145): one Supabase Auth user, Read/Write on triton-models
--    and triton-backup through the Storage API (upsert needs SELECT, INSERT and
--    UPDATE). No DELETE.
-- ============================================================================
-- Replace every <deployer-uuid> with that user's id (Dashboard > Authentication >
-- Users) before applying. Left as is, the ::uuid cast fails and the whole file
-- rolls back. docs/SupabaseBucketConfig.md has the steps.

DROP POLICY IF EXISTS "triton_deployer_select_models" ON storage.objects;
CREATE POLICY "triton_deployer_select_models"
ON storage.objects
FOR SELECT
TO authenticated
USING (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-models');

DROP POLICY IF EXISTS "triton_deployer_insert_models" ON storage.objects;
CREATE POLICY "triton_deployer_insert_models"
ON storage.objects
FOR INSERT
TO authenticated
WITH CHECK (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-models');

DROP POLICY IF EXISTS "triton_deployer_update_models" ON storage.objects;
CREATE POLICY "triton_deployer_update_models"
ON storage.objects
FOR UPDATE
TO authenticated
USING (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-models')
WITH CHECK (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-models');

DROP POLICY IF EXISTS "triton_deployer_select_backup" ON storage.objects;
CREATE POLICY "triton_deployer_select_backup"
ON storage.objects
FOR SELECT
TO authenticated
USING (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-backup');

DROP POLICY IF EXISTS "triton_deployer_insert_backup" ON storage.objects;
CREATE POLICY "triton_deployer_insert_backup"
ON storage.objects
FOR INSERT
TO authenticated
WITH CHECK (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-backup');

DROP POLICY IF EXISTS "triton_deployer_update_backup" ON storage.objects;
CREATE POLICY "triton_deployer_update_backup"
ON storage.objects
FOR UPDATE
TO authenticated
USING (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-backup')
WITH CHECK (auth.uid() = '<deployer-uuid>'::uuid AND bucket_id = 'triton-backup');

COMMIT;
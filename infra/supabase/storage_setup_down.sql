BEGIN;

-- 1. Drop versioned path INSERT policy
DROP POLICY IF EXISTS "enforce_versioned_insert_artifacts_datasets" ON storage.objects;

-- 2. Drop retention policy table
DROP TABLE IF EXISTS public.storage_retention_policies;

-- 3. Remove configured buckets
DELETE FROM storage.buckets
WHERE id IN ('mlflow-artifacts', 'datasets', 'triton-backup');

COMMIT;
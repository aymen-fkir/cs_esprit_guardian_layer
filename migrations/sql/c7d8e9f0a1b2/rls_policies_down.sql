-- =============================================================================
-- rls_policies_down.sql  (revision c7d8e9f0a1b2)
-- =============================================================================

DROP POLICY IF EXISTS transformed_windows_training_writer_select
  ON public.transformed_windows;

DROP POLICY IF EXISTS dataset_build_checkpoints_reader_select
  ON public.dataset_build_checkpoints;
DROP POLICY IF EXISTS dataset_build_checkpoints_training_writer_select
  ON public.dataset_build_checkpoints;
DROP POLICY IF EXISTS dataset_build_checkpoints_training_writer_insert
  ON public.dataset_build_checkpoints;
DROP POLICY IF EXISTS dataset_build_checkpoints_training_writer_update
  ON public.dataset_build_checkpoints;
ALTER TABLE public.dataset_build_checkpoints DISABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS dataset_build_artifacts_reader_select
  ON public.dataset_build_artifacts;
DROP POLICY IF EXISTS dataset_build_artifacts_training_writer_select
  ON public.dataset_build_artifacts;
DROP POLICY IF EXISTS dataset_build_artifacts_training_writer_insert
  ON public.dataset_build_artifacts;
ALTER TABLE public.dataset_build_artifacts DISABLE ROW LEVEL SECURITY;

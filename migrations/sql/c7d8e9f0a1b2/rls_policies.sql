-- =============================================================================
-- rls_policies.sql  (revision c7d8e9f0a1b2)
-- =============================================================================

CREATE POLICY transformed_windows_training_writer_select
  ON public.transformed_windows FOR SELECT TO training_writer USING (true);

ALTER TABLE public.dataset_build_checkpoints ENABLE ROW LEVEL SECURITY;
CREATE POLICY dataset_build_checkpoints_reader_select
  ON public.dataset_build_checkpoints FOR SELECT TO reader USING (true);
CREATE POLICY dataset_build_checkpoints_training_writer_select
  ON public.dataset_build_checkpoints FOR SELECT TO training_writer USING (true);
CREATE POLICY dataset_build_checkpoints_training_writer_insert
  ON public.dataset_build_checkpoints FOR INSERT TO training_writer WITH CHECK (true);
CREATE POLICY dataset_build_checkpoints_training_writer_update
  ON public.dataset_build_checkpoints FOR UPDATE TO training_writer
  USING (true) WITH CHECK (true);

ALTER TABLE public.dataset_build_artifacts ENABLE ROW LEVEL SECURITY;
CREATE POLICY dataset_build_artifacts_reader_select
  ON public.dataset_build_artifacts FOR SELECT TO reader USING (true);
CREATE POLICY dataset_build_artifacts_training_writer_select
  ON public.dataset_build_artifacts FOR SELECT TO training_writer USING (true);
CREATE POLICY dataset_build_artifacts_training_writer_insert
  ON public.dataset_build_artifacts FOR INSERT TO training_writer WITH CHECK (true);

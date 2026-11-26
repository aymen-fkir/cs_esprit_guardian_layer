-- =============================================================================
-- rls_policies_down.sql  (revision 6f5b9f5ad44c)
-- Drop the policies created in rls_policies.sql and disable RLS.
-- =============================================================================

DROP POLICY IF EXISTS raw_readings_reader_select ON public.raw_readings;
DROP POLICY IF EXISTS raw_readings_raw_data_writer_select ON public.raw_readings;
DROP POLICY IF EXISTS raw_readings_raw_data_writer_insert ON public.raw_readings;
DROP POLICY IF EXISTS raw_readings_processed_writer_select ON public.raw_readings;

DROP POLICY IF EXISTS processed_readings_reader_select ON public.processed_readings;
DROP POLICY IF EXISTS processed_readings_processed_writer_select ON public.processed_readings;
DROP POLICY IF EXISTS processed_readings_processed_writer_insert ON public.processed_readings;
DROP POLICY IF EXISTS processed_readings_transform_writer_select ON public.processed_readings;

DROP POLICY IF EXISTS transformed_windows_reader_select ON public.transformed_windows;
DROP POLICY IF EXISTS transformed_windows_transform_writer_select ON public.transformed_windows;
DROP POLICY IF EXISTS transformed_windows_transform_writer_insert ON public.transformed_windows;
DROP POLICY IF EXISTS transformed_windows_inference_writer_select ON public.transformed_windows;

DROP POLICY IF EXISTS model_outputs_reader_select ON public.model_outputs;
DROP POLICY IF EXISTS model_outputs_inference_writer_select ON public.model_outputs;
DROP POLICY IF EXISTS model_outputs_inference_writer_insert ON public.model_outputs;

DROP POLICY IF EXISTS model_feature_sources_reader_select ON public.model_feature_sources;
DROP POLICY IF EXISTS model_feature_sources_training_writer_select ON public.model_feature_sources;
DROP POLICY IF EXISTS model_feature_sources_training_writer_insert ON public.model_feature_sources;

ALTER TABLE public.raw_readings          DISABLE ROW LEVEL SECURITY;
ALTER TABLE public.processed_readings    DISABLE ROW LEVEL SECURITY;
ALTER TABLE public.transformed_windows   DISABLE ROW LEVEL SECURITY;
ALTER TABLE public.model_outputs         DISABLE ROW LEVEL SECURITY;
ALTER TABLE public.model_feature_sources DISABLE ROW LEVEL SECURITY;
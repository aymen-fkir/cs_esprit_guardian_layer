-- =============================================================================
-- rls_policies.sql  (revision 6f5b9f5ad44c)
-- Enable RLS and create per-role SELECT/INSERT policies.
-- schema_owner owns the tables, so it is exempt from RLS and needs no policy.
-- Policies mirror the grants in grant_access.sql one to one.
-- =============================================================================

-- raw_readings
ALTER TABLE public.raw_readings ENABLE ROW LEVEL SECURITY;
CREATE POLICY raw_readings_reader_select
  ON public.raw_readings FOR SELECT TO reader USING (true);
CREATE POLICY raw_readings_raw_data_writer_select
  ON public.raw_readings FOR SELECT TO raw_data_writer USING (true);
CREATE POLICY raw_readings_raw_data_writer_insert
  ON public.raw_readings FOR INSERT TO raw_data_writer WITH CHECK (true);
CREATE POLICY raw_readings_processed_writer_select
  ON public.raw_readings FOR SELECT TO processed_writer USING (true);

-- processed_readings
ALTER TABLE public.processed_readings ENABLE ROW LEVEL SECURITY;
CREATE POLICY processed_readings_reader_select
  ON public.processed_readings FOR SELECT TO reader USING (true);
CREATE POLICY processed_readings_processed_writer_select
  ON public.processed_readings FOR SELECT TO processed_writer USING (true);
CREATE POLICY processed_readings_processed_writer_insert
  ON public.processed_readings FOR INSERT TO processed_writer WITH CHECK (true);
CREATE POLICY processed_readings_transform_writer_select
  ON public.processed_readings FOR SELECT TO transform_writer USING (true);

-- transformed_windows
ALTER TABLE public.transformed_windows ENABLE ROW LEVEL SECURITY;
CREATE POLICY transformed_windows_reader_select
  ON public.transformed_windows FOR SELECT TO reader USING (true);
CREATE POLICY transformed_windows_transform_writer_select
  ON public.transformed_windows FOR SELECT TO transform_writer USING (true);
CREATE POLICY transformed_windows_transform_writer_insert
  ON public.transformed_windows FOR INSERT TO transform_writer WITH CHECK (true);
CREATE POLICY transformed_windows_inference_writer_select
  ON public.transformed_windows FOR SELECT TO inference_writer USING (true);

-- model_outputs
ALTER TABLE public.model_outputs ENABLE ROW LEVEL SECURITY;
CREATE POLICY model_outputs_reader_select
  ON public.model_outputs FOR SELECT TO reader USING (true);
CREATE POLICY model_outputs_inference_writer_select
  ON public.model_outputs FOR SELECT TO inference_writer USING (true);
CREATE POLICY model_outputs_inference_writer_insert
  ON public.model_outputs FOR INSERT TO inference_writer WITH CHECK (true);

-- model_feature_sources
ALTER TABLE public.model_feature_sources ENABLE ROW LEVEL SECURITY;
CREATE POLICY model_feature_sources_reader_select
  ON public.model_feature_sources FOR SELECT TO reader USING (true);
CREATE POLICY model_feature_sources_training_writer_select
  ON public.model_feature_sources FOR SELECT TO training_writer USING (true);
CREATE POLICY model_feature_sources_training_writer_insert
  ON public.model_feature_sources FOR INSERT TO training_writer WITH CHECK (true);
-- =============================================================================
-- grant_access_down.sql  (revision 6f5b9f5ad44c)
-- Reverts grant_access.sql: grants, default privileges and table ownership.
-- Note: the Supabase anon/authenticated revokes are deliberately NOT undone,
-- re-granting API access is never the desired rollback.
-- =============================================================================

-- Table and sequence grants
REVOKE INSERT, SELECT ON TABLE public.raw_readings          FROM raw_data_writer;
REVOKE SELECT         ON TABLE public.raw_readings          FROM processed_writer;
REVOKE INSERT, SELECT ON TABLE public.processed_readings    FROM processed_writer;
REVOKE SELECT         ON TABLE public.processed_readings    FROM transform_writer;
REVOKE INSERT, SELECT ON TABLE public.transformed_windows   FROM transform_writer;
REVOKE SELECT         ON TABLE public.transformed_windows   FROM inference_writer;
REVOKE INSERT, SELECT ON TABLE public.model_outputs         FROM inference_writer;
REVOKE INSERT, SELECT ON TABLE public.model_feature_sources FROM training_writer;

REVOKE USAGE ON SEQUENCE public.raw_readings_id_seq          FROM raw_data_writer;
REVOKE USAGE ON SEQUENCE public.processed_readings_id_seq    FROM processed_writer;
REVOKE USAGE ON SEQUENCE public.transformed_windows_id_seq   FROM transform_writer;
REVOKE USAGE ON SEQUENCE public.model_outputs_id_seq         FROM inference_writer;
REVOKE USAGE ON SEQUENCE public.model_feature_sources_id_seq FROM training_writer;

-- reader
REVOKE SELECT ON TABLE
  public.raw_readings,
  public.processed_readings,
  public.transformed_windows,
  public.model_outputs,
  public.model_feature_sources
FROM reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE SELECT ON TABLES FROM reader;
ALTER DEFAULT PRIVILEGES FOR ROLE schema_owner IN SCHEMA public REVOKE SELECT ON TABLES FROM reader;

-- Hand ownership back to the role running the migration
ALTER TABLE public.raw_readings          OWNER TO CURRENT_USER;
ALTER TABLE public.processed_readings    OWNER TO CURRENT_USER;
ALTER TABLE public.transformed_windows   OWNER TO CURRENT_USER;
ALTER TABLE public.model_outputs         OWNER TO CURRENT_USER;
ALTER TABLE public.model_feature_sources OWNER TO CURRENT_USER;
ALTER TABLE public.alembic_version       OWNER TO CURRENT_USER;

-- Schema access
REVOKE USAGE ON SCHEMA public FROM
  reader,
  raw_data_writer,
  processed_writer,
  transform_writer,
  inference_writer,
  training_writer;
REVOKE USAGE, CREATE ON SCHEMA public FROM schema_owner;
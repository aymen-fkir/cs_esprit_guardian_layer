-- =============================================================================
-- grant_access.sql  (revision 6f5b9f5ad44c)
-- Ownership, schema/table/sequence grants, and default privileges.
-- No existence guards on purpose: a missing table, sequence or role must fail
-- the migration loudly instead of silently skipping a grant.
-- =============================================================================

-- Precondition: service roles are created out-of-band by 01_create_users.sql
DO $$
DECLARE
  r text;
BEGIN
  FOREACH r IN ARRAY ARRAY[
    'reader', 'raw_data_writer', 'processed_writer', 'transform_writer',
    'inference_writer', 'training_writer', 'schema_owner'
  ] LOOP
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
      RAISE EXCEPTION USING MESSAGE =
        'Required role is missing, run 01_create_users.sql first. Role = ' || r;
    END IF;
  END LOOP;
END
$$;

-- Schema access
GRANT USAGE ON SCHEMA public TO
  reader,
  raw_data_writer,
  processed_writer,
  transform_writer,
  inference_writer,
  training_writer;
GRANT USAGE, CREATE ON SCHEMA public TO schema_owner;

-- Table ownership (owned sequences follow their table)
ALTER TABLE public.raw_readings          OWNER TO schema_owner;
ALTER TABLE public.processed_readings    OWNER TO schema_owner;
ALTER TABLE public.transformed_windows   OWNER TO schema_owner;
ALTER TABLE public.model_outputs         OWNER TO schema_owner;
ALTER TABLE public.model_feature_sources OWNER TO schema_owner;
ALTER TABLE public.alembic_version       OWNER TO schema_owner;

-- reader: SELECT on the pipeline tables only (no sequence access at all)
GRANT SELECT ON TABLE
  public.raw_readings,
  public.processed_readings,
  public.transformed_windows,
  public.model_outputs,
  public.model_feature_sources
TO reader;

-- reader: SELECT on future tables created by the migration role or schema_owner
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO reader;
ALTER DEFAULT PRIVILEGES FOR ROLE schema_owner IN SCHEMA public GRANT SELECT ON TABLES TO reader;

-- Writers get INSERT plus SELECT on the table they write to, because
-- INSERT ... RETURNING (used by the ORM to fetch the new id) needs SELECT.
-- Sequences get USAGE only: nextval() works, setval() does not.

-- raw_readings: raw_data_writer (INSERT, SELECT), processed_writer (SELECT)
GRANT INSERT, SELECT ON TABLE public.raw_readings TO raw_data_writer;
GRANT SELECT ON TABLE public.raw_readings TO processed_writer;
GRANT USAGE ON SEQUENCE public.raw_readings_id_seq TO raw_data_writer;

-- processed_readings: processed_writer (INSERT, SELECT), transform_writer (SELECT)
GRANT INSERT, SELECT ON TABLE public.processed_readings TO processed_writer;
GRANT SELECT ON TABLE public.processed_readings TO transform_writer;
GRANT USAGE ON SEQUENCE public.processed_readings_id_seq TO processed_writer;

-- transformed_windows: transform_writer (INSERT, SELECT), inference_writer (SELECT)
GRANT INSERT, SELECT ON TABLE public.transformed_windows TO transform_writer;
GRANT SELECT ON TABLE public.transformed_windows TO inference_writer;
GRANT USAGE ON SEQUENCE public.transformed_windows_id_seq TO transform_writer;

-- model_outputs: inference_writer (INSERT, SELECT)
GRANT INSERT, SELECT ON TABLE public.model_outputs TO inference_writer;
GRANT USAGE ON SEQUENCE public.model_outputs_id_seq TO inference_writer;

-- model_feature_sources: training_writer (INSERT, SELECT)
GRANT INSERT, SELECT ON TABLE public.model_feature_sources TO training_writer;
GRANT USAGE ON SEQUENCE public.model_feature_sources_id_seq TO training_writer;

-- Supabase only: keep the REST API roles away from these tables.
-- Skipped automatically on plain PostgreSQL where these roles do not exist.
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
    REVOKE ALL ON TABLE
      public.raw_readings, public.processed_readings, public.transformed_windows,
      public.model_outputs, public.model_feature_sources, public.alembic_version
    FROM anon;
    REVOKE ALL ON SEQUENCE
      public.raw_readings_id_seq, public.processed_readings_id_seq,
      public.transformed_windows_id_seq, public.model_outputs_id_seq,
      public.model_feature_sources_id_seq
    FROM anon;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    REVOKE ALL ON TABLE
      public.raw_readings, public.processed_readings, public.transformed_windows,
      public.model_outputs, public.model_feature_sources, public.alembic_version
    FROM authenticated;
    REVOKE ALL ON SEQUENCE
      public.raw_readings_id_seq, public.processed_readings_id_seq,
      public.transformed_windows_id_seq, public.model_outputs_id_seq,
      public.model_feature_sources_id_seq
    FROM authenticated;
  END IF;
END
$$;
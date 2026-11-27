-- =============================================================================
-- grant_access.sql  (revision c7d8e9f0a1b2)
-- Dataset builder tables + training_writer SELECT on transformed_windows (#140).
-- =============================================================================

ALTER TABLE public.dataset_build_checkpoints OWNER TO schema_owner;
ALTER TABLE public.dataset_build_artifacts OWNER TO schema_owner;

GRANT SELECT ON TABLE public.transformed_windows TO training_writer;

GRANT SELECT ON TABLE
  public.dataset_build_checkpoints,
  public.dataset_build_artifacts
TO reader;

GRANT INSERT, SELECT, UPDATE ON TABLE public.dataset_build_checkpoints TO training_writer;
GRANT INSERT, SELECT ON TABLE public.dataset_build_artifacts TO training_writer;
GRANT USAGE ON SEQUENCE public.dataset_build_checkpoints_id_seq TO training_writer;
GRANT USAGE ON SEQUENCE public.dataset_build_artifacts_id_seq TO training_writer;

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
    REVOKE ALL ON TABLE
      public.dataset_build_checkpoints, public.dataset_build_artifacts
    FROM anon;
    REVOKE ALL ON SEQUENCE
      public.dataset_build_checkpoints_id_seq, public.dataset_build_artifacts_id_seq
    FROM anon;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    REVOKE ALL ON TABLE
      public.dataset_build_checkpoints, public.dataset_build_artifacts
    FROM authenticated;
    REVOKE ALL ON SEQUENCE
      public.dataset_build_checkpoints_id_seq, public.dataset_build_artifacts_id_seq
    FROM authenticated;
  END IF;
END
$$;

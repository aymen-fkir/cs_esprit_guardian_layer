-- =============================================================================
-- grant_access_down.sql  (revision c7d8e9f0a1b2)
-- =============================================================================

REVOKE SELECT ON TABLE public.transformed_windows FROM training_writer;

REVOKE INSERT, SELECT, UPDATE ON TABLE public.dataset_build_checkpoints FROM training_writer;
REVOKE INSERT, SELECT ON TABLE public.dataset_build_artifacts FROM training_writer;
REVOKE USAGE ON SEQUENCE public.dataset_build_checkpoints_id_seq FROM training_writer;
REVOKE USAGE ON SEQUENCE public.dataset_build_artifacts_id_seq FROM training_writer;

REVOKE SELECT ON TABLE public.dataset_build_checkpoints FROM reader;
REVOKE SELECT ON TABLE public.dataset_build_artifacts FROM reader;

ALTER TABLE public.dataset_build_checkpoints OWNER TO CURRENT_USER;
ALTER TABLE public.dataset_build_artifacts OWNER TO CURRENT_USER;

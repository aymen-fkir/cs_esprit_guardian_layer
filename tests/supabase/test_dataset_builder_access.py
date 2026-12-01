"""Database access the dataset builder needs (#140), checked per role.

``processed_readings`` has row-level security on: a role with the GRANT but no
policy reads zero rows instead of getting an error, so the check reads a row back.
"""

import os

import psycopg
import pytest

DATABASE_URL = os.environ.get("DATABASE_URL")


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
def test_training_writer_can_read_processed_readings() -> None:
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        # rolled back at the end: nothing is left in the shared database
        with conn.transaction(force_rollback=True):
            raw = conn.execute(
                "INSERT INTO public.raw_readings (data) VALUES ('{}') RETURNING id"
            ).fetchone()
            assert raw is not None
            reading = conn.execute(
                """
                INSERT INTO public.processed_readings
                    (raw_reading_id, sensor_id, timestamp, value, unit)
                VALUES (%s, 'rls-check-sensor', now(), 1.0, 'm')
                RETURNING id
                """,
                (raw[0],),
            ).fetchone()
            assert reading is not None

            conn.execute("SET LOCAL ROLE training_writer")
            rows = conn.execute(
                "SELECT sensor_id FROM public.processed_readings WHERE id = %s",
                (reading[0],),
            ).fetchall()
            assert rows == [("rls-check-sensor",)], (
                f"training_writer could not read processed_readings, got {rows}"
            )


_ARTIFACT_INSERT = """
    INSERT INTO public.dataset_build_artifacts (
        uri, content_hash, horizon, feature_schema, label_model,
        label_model_version, row_counts_split, row_counts_class, time_start, time_end
    )
    VALUES (
        'memory://rls-check', repeat('0', 64), 'rls-check', '["mean"]', 'm', 'v1',
        '{"train": 1}', '{"normal": 1}', now(), now()
    )
    RETURNING id
"""


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
def test_training_writer_moves_the_checkpoint() -> None:
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction(force_rollback=True):
            conn.execute("SET LOCAL ROLE training_writer")
            conn.execute(
                """
                INSERT INTO public.dataset_build_checkpoints (horizon, last_window_end)
                VALUES ('rls-check', now())
                """
            )
            moved = conn.execute(
                """
                UPDATE public.dataset_build_checkpoints
                SET last_window_end = now() + interval '1 hour'
                WHERE horizon = 'rls-check'
                RETURNING horizon
                """
            ).fetchall()
            assert moved == [("rls-check",)]
            # the builder locks the row while it checks the cursor (needs UPDATE)
            locked = conn.execute(
                """
                SELECT horizon FROM public.dataset_build_checkpoints
                WHERE horizon = 'rls-check' FOR UPDATE
                """
            ).fetchall()
            assert locked == [("rls-check",)]


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
def test_training_writer_records_an_artifact_but_cannot_change_it() -> None:
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction(force_rollback=True):
            conn.execute("SET LOCAL ROLE training_writer")
            artifact = conn.execute(_ARTIFACT_INSERT).fetchone()
            assert artifact is not None
        # append-only, like the datasets bucket: no UPDATE grant
        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege),
            conn.transaction(force_rollback=True),
        ):
            conn.execute("SET LOCAL ROLE training_writer")
            conn.execute(
                "UPDATE public.dataset_build_artifacts SET uri = 'memory://changed'"
            )


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
def test_reader_reads_build_tables_but_cannot_write_them() -> None:
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction(force_rollback=True):
            artifact = conn.execute(_ARTIFACT_INSERT).fetchone()
            assert artifact is not None
            conn.execute(
                """
                INSERT INTO public.dataset_build_checkpoints (horizon, last_window_end)
                VALUES ('rls-check', now())
                """
            )
            conn.execute("SET LOCAL ROLE reader")
            assert conn.execute(
                "SELECT id FROM public.dataset_build_artifacts WHERE id = %s",
                (artifact[0],),
            ).fetchall() == [(artifact[0],)]
            assert conn.execute(
                """
                SELECT horizon FROM public.dataset_build_checkpoints
                WHERE horizon = 'rls-check'
                """
            ).fetchall() == [("rls-check",)]
        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege),
            conn.transaction(force_rollback=True),
        ):
            conn.execute("SET LOCAL ROLE reader")
            conn.execute(
                """
                INSERT INTO public.dataset_build_checkpoints (horizon)
                VALUES ('rls-check')
                """
            )

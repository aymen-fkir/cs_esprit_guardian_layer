"""The dataset builder's role can read its source table (#140).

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

import os
import uuid
from collections.abc import Iterator
from urllib.parse import quote

import httpx
import psycopg
import pytest

DATABASE_URL = os.environ.get("DATABASE_URL")
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")

FIXTURE_OBJECTS = [
    (
        "11111111-1111-1111-1111-111111111201",
        "mlflow-artifacts",
        "exp_1/run_1/model.onnx",
    ),
    ("11111111-1111-1111-1111-111111111202", "mlflow-artifacts", "plots/roc_curve.png"),
    (
        "11111111-1111-1111-1111-111111111203",
        "mlflow-artifacts",
        "exp_1/run_1/plots/loss.png",
    ),
    ("11111111-1111-1111-1111-111111111204", "datasets", "telemetry/v1/train.parquet"),
    (
        "11111111-1111-1111-1111-111111111205",
        "triton-models",
        "guardian_model/1/model.plan",
    ),
    (
        "11111111-1111-1111-1111-111111111206",
        "triton-backup",
        "snapshots/2026-11-25/model.tar.gz",
    ),
]

ALLOWED_READS = [
    ("mlflow_user", "mlflow-artifacts", "exp_1/run_1/model.onnx"),
    ("training_writer", "mlflow-artifacts", "exp_1/run_1/model.onnx"),
    ("training_writer", "datasets", "telemetry/v1/train.parquet"),
    ("training_writer", "triton-models", "guardian_model/1/model.plan"),
    ("training_writer", "triton-backup", "snapshots/2026-11-25/model.tar.gz"),
    ("inference_writer", "triton-models", "guardian_model/1/model.plan"),
    ("reader", "mlflow-artifacts", "plots/roc_curve.png"),
    ("reader", "mlflow-artifacts", "exp_1/run_1/plots/loss.png"),
]

ALLOWED_INSERTS = [
    ("mlflow_user", "mlflow-artifacts", "exp_2/run_1/artifact.bin"),
    ("training_writer", "datasets", "telemetry/v2/train.parquet"),
    ("training_writer", "triton-models", "guardian_model/2/model.plan"),
    ("training_writer", "triton-backup", "snapshots/2026-11-25/extra.tar.gz"),
]

ALLOWED_UPDATES = [
    (
        "training_writer",
        "11111111-1111-1111-1111-111111111205",
        "triton-models",
        "guardian_model/1/model_v1_updated.plan",
    ),
    (
        "training_writer",
        "11111111-1111-1111-1111-111111111206",
        "triton-backup",
        "snapshots/2026-11-25/model_updated.tar.gz",
    ),
]


def _delete_storage_objects_via_api(objects: list[tuple[str, str]]) -> None:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY or not objects:
        return
    headers = {
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
    }
    with httpx.Client(headers=headers, timeout=15.0) as client:
        for bucket_id, object_name in objects:
            encoded_name = quote(object_name, safe="/")
            url = f"{SUPABASE_URL}/storage/v1/object/{bucket_id}/{encoded_name}"
            resp = client.delete(url)
            # 200/204 = deleted; 404 = already absent
            if resp.status_code not in (200, 204, 404):
                resp.raise_for_status()


@pytest.fixture(scope="module")
def created_storage_objects() -> Iterator[list[tuple[str, str]]]:
    created: list[tuple[str, str]] = []
    yield created
    _delete_storage_objects_via_api(created)


def _seed_fixtures(conn: psycopg.Connection) -> None:
    conn.execute(
        """
        INSERT INTO storage.buckets (id, name, public)
        VALUES
            ('mlflow-artifacts', 'mlflow-artifacts', false),
            ('datasets', 'datasets', false),
            ('triton-models', 'triton-models', false),
            ('triton-backup', 'triton-backup', false)
        ON CONFLICT (id) DO NOTHING
        """
    )
    for obj_id, bucket_id, name in FIXTURE_OBJECTS:
        conn.execute(
            """
            INSERT INTO storage.objects (id, bucket_id, name)
            VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET bucket_id = EXCLUDED.bucket_id,
            name = EXCLUDED.name
            """,
            (obj_id, bucket_id, name),
        )


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
@pytest.mark.parametrize("role,bucket_id,object_name", ALLOWED_READS)
def test_role_can_read_allowed_bucket_and_path(
    role: str, bucket_id: str, object_name: str
):
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction():
            _seed_fixtures(conn)
            conn.execute(f"SET LOCAL ROLE {role}")  # pyright: ignore[reportCallIssue, reportArgumentType]
            rows = conn.execute(
                "SELECT name FROM storage.objects WHERE bucket_id = %s AND name = %s",
                (bucket_id, object_name),
            ).fetchall()
            assert rows == [(object_name,)], (
                f"Expected {role} to read {bucket_id}/{object_name}, got {rows}"
            )


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
@pytest.mark.parametrize("role,bucket_id,object_name", ALLOWED_INSERTS)
def test_role_can_insert_into_allowed_bucket(
    role: str,
    bucket_id: str,
    object_name: str,
    created_storage_objects: list[tuple[str, str]],
):
    new_id = str(uuid.uuid4())
    unique_name = f"{object_name}.{uuid.uuid4().hex[:8]}"
    created_storage_objects.append((bucket_id, unique_name))
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction():
            _seed_fixtures(conn)
            conn.execute(f"SET LOCAL ROLE {role}")  # pyright: ignore[reportCallIssue, reportArgumentType]
            inserted = conn.execute(
                """
                INSERT INTO storage.objects (id, bucket_id, name)
                VALUES (%s, %s, %s)
                RETURNING name
                """,
                (new_id, bucket_id, unique_name),
            ).fetchone()
            assert inserted == (unique_name,)


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
@pytest.mark.parametrize("role,object_id,bucket_id,updated_name", ALLOWED_UPDATES)
def test_role_can_update_allowed_bucket(
    role: str, object_id: str, bucket_id: str, updated_name: str
):
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction():
            _seed_fixtures(conn)
            conn.execute(f"SET LOCAL ROLE {role}")  # pyright: ignore[reportCallIssue, reportArgumentType]
            res = conn.execute(
                """
                UPDATE storage.objects
                SET name = %s
                WHERE id = %s AND bucket_id = %s
                RETURNING name
                """,
                (updated_name, object_id, bucket_id),
            ).fetchone()
            assert res == (updated_name,)

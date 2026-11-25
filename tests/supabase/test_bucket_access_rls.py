import os

import psycopg
import pytest

DATABASE_URL = os.environ.get("DATABASE_URL")

FORBIDDEN_READS = [
    # (role, bucket_id, object_name)
    ("mlflow_user", "datasets", "iris/v1/train.parquet"),
    ("mlflow_user", "triton-models", "model_a/1/model.plan"),
    ("mlflow_user", "triton-backup", "backup_20261125/model_a.tar.gz"),
    ("inference_writer", "mlflow-artifacts", "exp_1/run_1/model.onnx"),
    ("inference_writer", "datasets", "iris/v1/train.parquet"),
    ("inference_writer", "triton-backup", "backup_20261125/model_a.tar.gz"),
    ("reader", "datasets", "iris/v1/train.parquet"),
    ("reader", "triton-models", "model_a/1/model.plan"),
    ("reader", "triton-backup", "backup_20261125/model_a.tar.gz"),
    ("reader", "mlflow-artifacts", "exp_1/run_1/model.onnx"),
]

FORBIDDEN_WRITES = [
    # (role, bucket_id, object_name)
    ("mlflow_user", "datasets", "iris/v2/test.parquet"),
    ("mlflow_user", "triton-models", "model_a/2/model.plan"),
    ("mlflow_user", "triton-backup", "backup_20261125/extra.tar.gz"),
    ("inference_writer", "triton-models", "model_a/2/model.plan"),
    ("inference_writer", "mlflow-artifacts", "exp_1/run_2/model.onnx"),
    ("reader", "mlflow-artifacts", "plots/unauthorized.png"),
]


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
@pytest.mark.parametrize("role,bucket_id,object_name", FORBIDDEN_READS)
def test_role_cannot_read_forbidden_bucket_or_path(
    role: str, bucket_id: str, object_name: str
):
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction():
            conn.execute(
                """
                INSERT INTO storage.objects (id, bucket_id, name)
                VALUES ('22222222-2222-2222-2222-222222222201', %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (bucket_id, object_name),
            )
            conn.execute(f"SET LOCAL ROLE {role}")  # pyright: ignore[reportCallIssue, reportArgumentType]
            rows = conn.execute(
                "SELECT 1 FROM storage.objects WHERE bucket_id = %s AND name = %s",
                (bucket_id, object_name),
            ).fetchall()
            assert rows == [], f"{role} unexpectedly read {bucket_id}/{object_name}"


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
@pytest.mark.parametrize("role,bucket_id,object_name", FORBIDDEN_WRITES)
def test_role_cannot_insert_into_forbidden_bucket(
    role: str, bucket_id: str, object_name: str
):
    with psycopg.connect(DATABASE_URL) as conn:  # pyright: ignore[reportArgumentType]
        with conn.transaction():
            conn.execute(f"SET LOCAL ROLE {role}")  # pyright: ignore[reportCallIssue, reportArgumentType]
            with pytest.raises(psycopg.Error):
                conn.execute(
                    "INSERT INTO storage.objects (bucket_id, name) VALUES (%s, %s)",
                    (bucket_id, object_name),
                )

"""Daily Airflow entry points for the short- and long-window training modules."""

from __future__ import annotations

import os
import subprocess
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.operators.python import PythonOperator
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount

from airflow import DAG

PROJECT_GIT_DIR = Path("/opt/guardian-layer")
TRAINING_IMAGE = "guardian-training:local"
NETWORK_NAME = "shared-backend"
SECRETS_VOLUME = "airflow_training_secrets"
ARTIFACTS_VOLUME = "airflow_training_artifacts"


def _source_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_GIT_DIR), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if not commit:
        raise RuntimeError("Could not determine the source Git commit.")
    return commit


def _training_dag(horizon: str) -> DAG:
    dag_id = f"train_{horizon}_models"
    with DAG(
        dag_id=dag_id,
        description=f"Train and publish the {horizon}-window Guardian model.",
        schedule="@daily",
        start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
        catchup=False,
        max_active_runs=1,
        default_args={"owner": "guardian-layer", "retries": 0},
        tags=["training", horizon],
    ) as dag:
        source_commit = PythonOperator(
            task_id="source_commit",
            python_callable=_source_commit,
        )
        train_model = DockerOperator(
            task_id="train_model",
            image=TRAINING_IMAGE,
            command=[
                "python",
                "-m",
                "guardian_layer.mlops.run_training_notebook",
                "--horizon",
                horizon,
            ],
            docker_url="unix://var/run/docker.sock",
            network_mode=NETWORK_NAME,
            mounts=[
                Mount(
                    source=SECRETS_VOLUME,
                    target="/app/secrets",
                    type="volume",
                    read_only=True,
                ),
                Mount(
                    source=ARTIFACTS_VOLUME,
                    target="/artifacts",
                    type="volume",
                ),
            ],
            environment={
                "MLFLOW_TRACKING_URI": "http://mlflow:5000",
                "MLFLOW_TRACKING_USERNAME": "airflow",
                "MLFLOW_S3_ENDPOINT_URL": os.environ.get("MLFLOW_S3_ENDPOINT_URL", ""),
                "MLFLOW_S3_REGION": os.environ.get("MLFLOW_S3_REGION", ""),
                "GIT_COMMIT": "{{ ti.xcom_pull(task_ids='source_commit') }}",
                "AIRFLOW_CTX_DAG_ID": "{{ dag.dag_id }}",
                "AIRFLOW_CTX_DAG_RUN_ID": "{{ run_id }}",
                "GUARDIAN_TRAINING_OUTPUT_ROOT": "/artifacts",
            },
            auto_remove="success",
            mount_tmp_dir=False,
            working_dir="/app",
            execution_timeout=timedelta(hours=2),
        )
        source_commit >> train_model
    return dag


train_short_models = _training_dag("short")
train_long_models = _training_dag("long")

"""Hourly expiry of comparison-gate candidates left pending too long (#142).

`expire_candidates` calls `expire_stale_candidates` in the training image (a docker
task, no command line).
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.decorators import task
from docker.types import Mount

TRAINING_IMAGE = "guardian-training:local"
NETWORK_NAME = "shared-backend"
SECRETS_VOLUME = "airflow_training_secrets"


@task.docker(
    task_id="expire_candidates",
    image=TRAINING_IMAGE,
    docker_url="unix://var/run/docker.sock",
    network_mode=NETWORK_NAME,
    mounts=[
        Mount(
            source=SECRETS_VOLUME,
            target="/app/secrets",
            type="volume",
            read_only=True,
        ),
    ],
    environment={
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MLFLOW_TRACKING_USERNAME": "airflow",
    },
    auto_remove="success",
    mount_tmp_dir=False,
    working_dir="/app",
    execution_timeout=timedelta(minutes=15),
)
def expire_candidates() -> list[str]:
    # imported here: this body runs in the training image, not in Airflow
    from guardian_layer.mlops.gate.expiry import expire_stale_candidates

    return [f"{ref.model_name} v{ref.version}" for ref in expire_stale_candidates()]


with DAG(
    dag_id="expire_candidates",
    description="Expire pending model candidates older than candidate_max_age_hours.",
    schedule="@hourly",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "guardian-layer", "retries": 0},
    tags=["mlops", "comparison-gate"],
) as dag:
    expire_candidates()

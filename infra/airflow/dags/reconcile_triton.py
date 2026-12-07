"""Hourly check that production Triton serves what MLflow calls production (#145).

`reconcile` calls `reconcile_production` in the training image (a docker task, no
command line). It emails and fails when a production model's READY versions on
Triton differ from its `production` alias, or when Triton cannot be reached.
Staging is not checked.
"""

from __future__ import annotations

import os
from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.decorators import task
from docker.types import Mount
from training_alerts import send_failure_alert

TRAINING_IMAGE = "guardian-training:local"
NETWORK_NAME = "shared-backend"
SECRETS_VOLUME = "airflow_training_secrets"
SMTP_ENV_KEYS = (
    "GUARDIAN_SMTP_HOST",
    "GUARDIAN_SMTP_PORT",
    "GUARDIAN_SMTP_SENDER",
    "GUARDIAN_SMTP_USERNAME",
)


def _reconcile_environment() -> dict[str, str]:
    env = {
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MLFLOW_TRACKING_USERNAME": "airflow",
        # the logger defaults to WARNING; Fluent Bit ships these logs to OpenSearch
        "GUARDIAN_LAYER_LOG": "INFO",
        "GUARDIAN_LAYER_LOG_FORMAT": "json",
    }
    for key in SMTP_ENV_KEYS:
        value = os.environ.get(key, "").strip()
        if value:
            env[key] = value
    return env


@task.docker(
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
    environment=_reconcile_environment(),
    auto_remove="success",
    mount_tmp_dir=False,
    working_dir="/app",
    execution_timeout=timedelta(minutes=10),
)
def reconcile() -> None:
    # imported here: this body runs in the training image, not in Airflow
    from guardian_layer.mlops.deploy.reconcile import reconcile_production

    reconcile_production()


with DAG(
    dag_id="reconcile_triton",
    description="Check production Triton serves the MLflow production versions.",
    schedule="@hourly",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "guardian-layer",
        "retries": 0,
        # emails when any task fails, also the ones the deploy's own alert misses
        "on_failure_callback": send_failure_alert,
    },
    tags=["triton", "deploy"],
) as dag:
    reconciled = reconcile()

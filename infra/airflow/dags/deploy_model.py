"""Deploys one exported, deployable model version to a Triton environment (#145).

`triton_export` triggers this DAG with {"model_name", "version", "environment"}.
`deploy` calls `deploy_model` in the training image (a docker task, no command line):
it copies the export to Supabase, loads it on that environment's Triton, checks it,
then moves the MLflow aliases, and it rolls back and emails on any failure.
docs/triton-deploy.md is the runbook.
"""

from __future__ import annotations

import os
from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.decorators import task
from airflow.models.param import Param
from docker.types import Mount
from training_alerts import send_failure_alert

# same image, network and secrets volume as triton_export.py; config/ is not
# mounted into the Airflow container, so these stay module constants like there
TRAINING_IMAGE = "guardian-training:local"
NETWORK_NAME = "shared-backend"
SECRETS_VOLUME = "airflow_training_secrets"
# must match config/settings.yaml triton_deploy.environments (a test checks it)
PRODUCTION_MODELS = ["short_window", "long_window_24h"]
STAGING_MODELS = ["staging_short_window"]
ENVIRONMENTS = ["production", "staging"]
# the model repository volume each Triton serves from, and where this task sees it
REPOSITORY_VOLUMES = {
    "triton_repository": "/triton/production",
    "triton_repository_staging": "/triton/staging",
}
SMTP_ENV_KEYS = (
    "GUARDIAN_SMTP_HOST",
    "GUARDIAN_SMTP_PORT",
    "GUARDIAN_SMTP_SENDER",
    "GUARDIAN_SMTP_USERNAME",
)


def _deploy_environment() -> dict[str, str]:
    env = {
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MLFLOW_TRACKING_USERNAME": "airflow",
        "SUPABASE_URL": os.environ.get("SUPABASE_URL", ""),
        "SUPABASE_PUBLISHABLE_KEY": os.environ.get("SUPABASE_PUBLISHABLE_KEY", ""),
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
        # mlflow_airflow_password.txt, supabase_deploy_password.txt and the alert
        # email files, never env vars
        Mount(
            source=SECRETS_VOLUME,
            target="/app/secrets",
            type="volume",
            read_only=True,
        ),
        *(
            Mount(source=volume, target=path, type="volume", read_only=False)
            for volume, path in REPOSITORY_VOLUMES.items()
        ),
    ],
    environment=_deploy_environment(),
    auto_remove="success",
    mount_tmp_dir=False,
    working_dir="/app",
    execution_timeout=timedelta(minutes=30),
)
def deploy(model_name: str, version: str, environment: str) -> dict[str, str | None]:
    # imported here: this body runs in the training image, not in Airflow
    from guardian_layer.mlops.deploy.deploy import deploy_model, deploy_payload

    return deploy_payload(deploy_model(model_name, version, environment))


with DAG(
    dag_id="deploy_model",
    description="Deploy one exported model version to Triton, with rollback.",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    # one deploy at a time: two would race on the volumes and the aliases
    max_active_runs=1,
    # a retry could repeat a half-done deploy; the rollback is the recovery
    default_args={
        "owner": "guardian-layer",
        "retries": 0,
        # emails when any task fails, also the ones the deploy's own alert misses
        "on_failure_callback": send_failure_alert,
    },
    params={
        "model_name": Param(type="string", enum=PRODUCTION_MODELS + STAGING_MODELS),
        "version": Param(type="string", pattern="^[1-9][0-9]*$"),
        "environment": Param(default="production", type="string", enum=ENVIRONMENTS),
    },
    tags=["triton", "deploy"],
) as dag:
    deployed = deploy(
        "{{ params.model_name }}", "{{ params.version }}", "{{ params.environment }}"
    )

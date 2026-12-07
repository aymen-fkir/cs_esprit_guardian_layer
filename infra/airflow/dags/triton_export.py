"""Exports one MLflow model version to Triton, then hands it to the deploy (#144, #145).

Trigger with {"model_name": "<name>", "version": "<n>", "environment": "production" |
"staging"}; the MLflow webhook receiver does this when a version is approved.
`start_triton` starts the pre-created `triton-validate` container and waits until
it is ready, `export_model` calls `export_to_triton` in the training image (a
docker task, no command line) and returns the result, and `stop_triton` stops
Triton even when the export failed. After a good export, `mark_deployable` sets the
version's status to deployable (it refuses an unapproved one) and `trigger_deploy`
starts the `deploy_model` DAG for it.
"""

from __future__ import annotations

import os
from datetime import timedelta

import docker
import httpx
import pendulum
from airflow import DAG
from airflow.decorators import task
from airflow.models.param import Param
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from docker.types import Mount
from training_alerts import send_failure_alert
from triton_validation import ValidationContainer

# same image, network and secrets volume as training_notebooks.py; config/ is not
# mounted into the Airflow container, so these stay module constants like there
TRAINING_IMAGE = "guardian-training:local"
NETWORK_NAME = "shared-backend"
SECRETS_VOLUME = "airflow_training_secrets"
TRITON_CONTAINER = "triton-validate"
TRITON_READY_URL = "http://triton-validate:8000/v2/health/ready"
TRITON_READY_TIMEOUT_S = 120.0
TRITON_POLL_S = 2.0
# must match config/settings.yaml triton_deploy.environments (a test checks it)
PRODUCTION_MODELS = ["short_window", "long_window_24h"]
STAGING_MODELS = ["staging_short_window"]
ENVIRONMENTS = ["production", "staging"]
# the logger defaults to WARNING; Fluent Bit ships these task logs to OpenSearch
LOG_ENV = {"GUARDIAN_LAYER_LOG": "INFO", "GUARDIAN_LAYER_LOG_FORMAT": "json"}


def _validation_container(http: httpx.Client) -> ValidationContainer:
    return ValidationContainer(
        docker.from_env(),
        TRITON_CONTAINER,
        TRITON_READY_URL,
        http,
        ready_timeout_s=TRITON_READY_TIMEOUT_S,
        poll_s=TRITON_POLL_S,
    )


def _start_triton() -> None:
    with httpx.Client(timeout=5.0) as http:
        _validation_container(http).start()


def _stop_triton() -> None:
    with httpx.Client(timeout=5.0) as http:
        _validation_container(http).stop()


@task.docker(
    image=TRAINING_IMAGE,
    docker_url="unix://var/run/docker.sock",
    network_mode=NETWORK_NAME,
    mounts=[
        # mlflow_airflow_password.txt and the S3 key files, never env vars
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
        "MLFLOW_S3_ENDPOINT_URL": (
            os.environ.get("MLFLOW_S3_ENDPOINT_URL")
            or os.environ.get("SUPABASE_S3_ENDPOINT", "")
        ),
        "MLFLOW_S3_REGION": (
            os.environ.get("MLFLOW_S3_REGION")
            or os.environ.get("SUPABASE_S3_REGION", "")
        ),
        "SUPABASE_S3_ENDPOINT": os.environ.get("SUPABASE_S3_ENDPOINT", ""),
        "SUPABASE_S3_REGION": os.environ.get("SUPABASE_S3_REGION", ""),
        **LOG_ENV,
    },
    auto_remove="success",
    mount_tmp_dir=False,
    working_dir="/app",
    execution_timeout=timedelta(minutes=30),
)
def export_model(model_name: str, version: str) -> dict[str, str | bool]:
    # imported here: this body runs in the training image, not in Airflow
    from guardian_layer.mlops.triton.export import export_payload, export_to_triton

    return export_payload(export_to_triton(model_name, version))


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
    environment={
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MLFLOW_TRACKING_USERNAME": "airflow",
        **LOG_ENV,
    },
    auto_remove="success",
    mount_tmp_dir=False,
    working_dir="/app",
    execution_timeout=timedelta(minutes=5),
)
def mark_deployable(model_name: str, version: str) -> None:
    # imported here: this body runs in the training image, not in Airflow
    from guardian_layer.mlops.deploy.deploy import mark_ready_to_deploy

    mark_ready_to_deploy(model_name, version)


with DAG(
    dag_id="triton_export",
    description="Export one MLflow model version to Triton and validate it.",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "guardian-layer",
        "retries": 0,
        # emails when any task fails, also the ones the deploy's own alert misses
        "on_failure_callback": send_failure_alert,
    },
    # checked by Airflow before any task runs
    params={
        "model_name": Param(type="string", enum=PRODUCTION_MODELS + STAGING_MODELS),
        "version": Param(type="string", pattern="^[1-9][0-9]*$"),
        "environment": Param(default="production", type="string", enum=ENVIRONMENTS),
    },
    tags=["triton", "export"],
) as dag:
    start_triton = PythonOperator(
        task_id="start_triton",
        python_callable=_start_triton,
    )
    exported = export_model("{{ params.model_name }}", "{{ params.version }}")
    # a teardown runs whether the export passed or failed, and is left out of the
    # run's state, so a failed export still fails the run
    stop_triton = PythonOperator(
        task_id="stop_triton",
        python_callable=_stop_triton,
    ).as_teardown(setups=start_triton)
    start_triton >> exported >> stop_triton
    # a refused mark_deployable fails, so the deploy is never triggered
    deployable = mark_deployable("{{ params.model_name }}", "{{ params.version }}")
    trigger_deploy = TriggerDagRunOperator(
        task_id="trigger_deploy",
        trigger_dag_id="deploy_model",
        # one run per version and environment: a rerun of the export skips it
        trigger_run_id=(
            "deploy__{{ params.environment }}__{{ params.model_name }}"
            "__v{{ params.version }}"
        ),
        conf={
            "model_name": "{{ params.model_name }}",
            "version": "{{ params.version }}",
            "environment": "{{ params.environment }}",
        },
        wait_for_completion=False,
        skip_when_already_exists=True,
    )
    exported >> deployable >> trigger_deploy

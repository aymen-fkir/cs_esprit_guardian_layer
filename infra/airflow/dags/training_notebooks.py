"""Daily training orchestration DAGs (#146).

Each horizon DAG expands a mapped TaskGroup per configured model:

1. build_dataset (training image)
2. require_dataset — skips on insufficient coverage (no retries)
3. train_and_publish (training image)
4. compare_gate (training image)

Heavy work runs in ``guardian-training:local``, not in the scheduler.
Each mapped TaskGroup instance is isolated per model so one model's failure or
skip does not block sibling models from completing.
"""

from __future__ import annotations

import os
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Any

import pendulum
import yaml
from airflow.decorators import dag, task, task_group
from airflow.exceptions import AirflowSkipException
from airflow.utils.trigger_rule import TriggerRule
from docker.types import Mount
from training_alerts import send_failure_alert

PROJECT_GIT_DIR = Path("/opt/guardian-layer")
SETTINGS_PATH = PROJECT_GIT_DIR / "config" / "settings.yaml"
TRAINING_IMAGE = "guardian-training:local"
NETWORK_NAME = "shared-backend"
SECRETS_VOLUME = "airflow_training_secrets"
ARTIFACTS_VOLUME = "airflow_training_artifacts"

_DEFAULT_ORCHESTRATION: dict[str, Any] = {
    "retries": 3,
    "retry_delay_seconds": 60.0,
    "retry_exponential_backoff": True,
    "short_schedule": "0 2 * * *",
    "long_schedule": "0 3 * * *",
}


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_orchestration_config() -> dict[str, Any]:
    """Read ``training_orchestration`` from settings.yaml with env overrides."""
    config = dict(_DEFAULT_ORCHESTRATION)
    settings_path = Path(os.environ.get("GUARDIAN_CONFIG", str(SETTINGS_PATH)))
    if settings_path.is_file():
        loaded = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        block = loaded.get("training_orchestration")
        if isinstance(block, dict):
            config.update(block)

    if env_retries := os.environ.get("GUARDIAN_TRAINING_RETRIES", "").strip():
        config["retries"] = int(env_retries)
    if env_delay := os.environ.get("GUARDIAN_TRAINING_RETRY_DELAY_SECONDS", "").strip():
        config["retry_delay_seconds"] = float(env_delay)
    if env_backoff := os.environ.get(
        "GUARDIAN_TRAINING_RETRY_EXPONENTIAL_BACKOFF", ""
    ).strip():
        config["retry_exponential_backoff"] = _parse_bool(env_backoff)
    if env_short := os.environ.get("GUARDIAN_TRAINING_SHORT_SCHEDULE", "").strip():
        config["short_schedule"] = env_short
    if env_long := os.environ.get("GUARDIAN_TRAINING_LONG_SCHEDULE", "").strip():
        config["long_schedule"] = env_long
    return config


_CONFIG = _load_orchestration_config()
RETRIES = int(_CONFIG["retries"])
RETRY_DELAY = timedelta(seconds=float(_CONFIG["retry_delay_seconds"]))
RETRY_EXPONENTIAL_BACKOFF = bool(_CONFIG["retry_exponential_backoff"])
SHORT_SCHEDULE = str(_CONFIG["short_schedule"])
LONG_SCHEDULE = str(_CONFIG["long_schedule"])

# One model per horizon today; expand stays correct when more are added.
MODELS: dict[str, list[dict[str, str]]] = {
    "short": [{"horizon": "short", "model_name": "short_window"}],
    "long": [{"horizon": "long", "model_name": "long_window_24h"}],
}

_DOCKER_MOUNTS = [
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
]


def _training_environment() -> dict[str, str]:
    env = {
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MLFLOW_TRACKING_USERNAME": "airflow",
        "MLFLOW_S3_ENDPOINT_URL": os.environ.get("MLFLOW_S3_ENDPOINT_URL", ""),
        "MLFLOW_S3_REGION": os.environ.get("MLFLOW_S3_REGION", ""),
        "SUPABASE_S3_ENDPOINT": os.environ.get("SUPABASE_S3_ENDPOINT", ""),
        "SUPABASE_S3_REGION": os.environ.get("SUPABASE_S3_REGION", ""),
        "GUARDIAN_DATABASE_URL": os.environ.get("GUARDIAN_DATABASE_URL", ""),
        "AIRFLOW_CTX_DAG_ID": "{{ dag.dag_id }}",
        "AIRFLOW_CTX_DAG_RUN_ID": "{{ run_id }}",
        "GUARDIAN_BUILD_START_TIME": "{{ data_interval_start.isoformat() }}",
        "GUARDIAN_BUILD_END_TIME": "{{ data_interval_end.isoformat() }}",
        "GUARDIAN_TRAINING_OUTPUT_ROOT": "/artifacts",
    }
    for key in (
        "GUARDIAN_SMTP_HOST",
        "GUARDIAN_SMTP_PORT",
        "GUARDIAN_SMTP_SENDER",
        "GUARDIAN_SMTP_USERNAME",
    ):
        value = os.environ.get(key, "").strip()
        if value:
            env[key] = value
    return env


def _docker_task_kwargs(
    *, trigger_rule: str = TriggerRule.ALL_SUCCESS
) -> dict[str, Any]:
    return {
        "image": TRAINING_IMAGE,
        "docker_url": "unix://var/run/docker.sock",
        "network_mode": NETWORK_NAME,
        "mounts": _DOCKER_MOUNTS,
        "environment": _training_environment(),
        "auto_remove": "success",
        "mount_tmp_dir": False,
        "working_dir": "/app",
        "execution_timeout": timedelta(hours=2),
        "retries": RETRIES,
        "retry_delay": RETRY_DELAY,
        "retry_exponential_backoff": RETRY_EXPONENTIAL_BACKOFF,
        "trigger_rule": trigger_rule,
    }


def _training_dag(horizon: str, schedule: str):
    models = MODELS[horizon]
    dag_id = f"train_{horizon}_models"

    @dag(
        dag_id=dag_id,
        description=(
            f"Build datasets, train, publish, and gate {horizon}-window models (#146)."
        ),
        schedule=schedule,
        start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
        catchup=False,
        max_active_runs=1,
        default_args={
            "owner": "guardian-layer",
            "retries": RETRIES,
            "retry_delay": RETRY_DELAY,
            "retry_exponential_backoff": RETRY_EXPONENTIAL_BACKOFF,
            "on_failure_callback": send_failure_alert,
        },
        tags=["training", "orchestration", horizon],
    )
    def _dag():
        @task(task_id="source_commit")
        def source_commit() -> str:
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

        @task_group(group_id="model")
        def model_pipeline(model: dict[str, str], git_commit: str):
            # Explicit ALL_SUCCESS within each mapped TaskGroup isolates failures
            # and skips to that model's map_index while sibling models continue.
            @task.docker(
                task_id="build_dataset",
                **_docker_task_kwargs(trigger_rule=TriggerRule.ALL_SUCCESS),
            )
            def build_dataset(model: dict[str, str]) -> dict[str, Any]:
                # body runs in the training image
                import os
                from datetime import datetime

                from guardian_layer.mlops.orchestration.build import run_dataset_build

                end_raw = os.environ["GUARDIAN_BUILD_END_TIME"]
                end_time = datetime.fromisoformat(end_raw.replace("Z", "+00:00"))
                start_raw = os.environ.get("GUARDIAN_BUILD_START_TIME", "").strip()
                start_time = (
                    datetime.fromisoformat(start_raw.replace("Z", "+00:00"))
                    if start_raw
                    else None
                )
                return run_dataset_build(
                    horizon=model["horizon"],
                    model_name=model["model_name"],
                    start_time=start_time,
                    end_time=end_time,
                )

            @task(
                task_id="require_dataset",
                retries=0,
                trigger_rule=TriggerRule.ALL_SUCCESS,
            )
            def require_dataset(build_result: dict[str, Any]) -> dict[str, Any]:
                if not build_result.get("ok"):
                    raise AirflowSkipException(
                        build_result.get("detail", "insufficient data")
                    )
                return build_result

            @task.docker(
                task_id="train_and_publish",
                **_docker_task_kwargs(trigger_rule=TriggerRule.ALL_SUCCESS),
            )
            def train_and_publish(
                build_result: dict[str, Any], git_commit: str
            ) -> dict[str, Any]:
                from guardian_layer.mlops.orchestration.train import (
                    run_train_and_publish,
                )

                return run_train_and_publish(
                    horizon=build_result["horizon"],
                    model_name=build_result["model_name"],
                    dataset_uri=build_result["uri"],
                    git_commit=git_commit,
                )

            @task.docker(
                task_id="compare_gate",
                **_docker_task_kwargs(trigger_rule=TriggerRule.ALL_SUCCESS),
            )
            def compare_gate(publication: dict[str, Any]) -> dict[str, Any]:
                from guardian_layer.mlops.orchestration.compare import run_compare_gate

                return run_compare_gate(
                    model_name=publication["model_name"],
                    model_version=publication["model_version"],
                )

            built = build_dataset(model)
            ready = require_dataset(built)
            trained = train_and_publish(ready, git_commit)
            compare_gate(trained)

        commit = source_commit()
        model_pipeline.partial(git_commit=commit).expand(model=models)

    return _dag()


train_short_models = _training_dag("short", SHORT_SCHEDULE)
train_long_models = _training_dag("long", LONG_SCHEDULE)

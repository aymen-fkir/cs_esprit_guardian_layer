"""Parse and structure tests for the `deploy_model` Airflow DAG (#145)."""

from __future__ import annotations

from datetime import timedelta

import pytest
from test_triton_export_dag import DAG_PATH, DAGS_DIR, load_dag

from guardian_layer.utils.config import get_settings

DEPLOY_DAG = DAGS_DIR / "deploy_model.py"


def test_deploy_model_dag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.test")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "sb_publishable_test")
    monkeypatch.setenv("GUARDIAN_SMTP_HOST", "smtp.real.test")
    monkeypatch.setenv("GUARDIAN_SMTP_PORT", "2525")
    monkeypatch.setenv("GUARDIAN_SMTP_SENDER", "alerts@real.test")
    monkeypatch.setenv("GUARDIAN_SMTP_USERNAME", "alerts-user")

    mod = load_dag(monkeypatch, "deploy_model_test", DEPLOY_DAG)

    assert mod.dag.kwargs["dag_id"] == "deploy_model"
    assert mod.dag.kwargs["schedule"] is None
    assert mod.dag.kwargs["max_active_runs"] == 1
    assert mod.dag.kwargs["default_args"]["retries"] == 0
    # review: a failure email no matter which task fails (#146's callback)
    assert (
        mod.dag.kwargs["default_args"]["on_failure_callback"] is mod.send_failure_alert
    )
    params = mod.dag.kwargs["params"]
    assert params["version"].pattern == "^[1-9][0-9]*$"
    assert params["environment"].enum == ["production", "staging"]
    assert params["model_name"].enum == [
        "short_window",
        "long_window_24h",
        "staging_short_window",
    ]

    options = mod.deployed.kwargs
    assert options["execution_timeout"] == timedelta(minutes=30)
    mounts = {m["Target"]: (m["Source"], m["ReadOnly"]) for m in options["mounts"]}
    assert mounts == {
        "/app/secrets": ("airflow_training_secrets", True),
        "/triton/production": ("triton_repository", False),
        "/triton/staging": ("triton_repository_staging", False),
    }
    env = options["environment"]
    assert env["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert env["MLFLOW_TRACKING_USERNAME"] == "airflow"
    assert env["SUPABASE_URL"] == "https://project.supabase.test"
    assert env["SUPABASE_PUBLISHABLE_KEY"] == "sb_publishable_test"
    assert env["GUARDIAN_LAYER_LOG"] == "INFO"
    assert env["GUARDIAN_LAYER_LOG_FORMAT"] == "json"
    assert env["GUARDIAN_SMTP_HOST"] == "smtp.real.test"
    assert env["GUARDIAN_SMTP_PORT"] == "2525"
    assert env["GUARDIAN_SMTP_SENDER"] == "alerts@real.test"
    assert env["GUARDIAN_SMTP_USERNAME"] == "alerts-user"
    assert mod.deployed.args == (
        "{{ params.model_name }}",
        "{{ params.version }}",
        "{{ params.environment }}",
    )


def test_dag_constants_match_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    environments = get_settings().triton_deploy.environments
    deploy = load_dag(monkeypatch, "deploy_model_test_constants", DEPLOY_DAG)
    export = load_dag(monkeypatch, "triton_export_test_constants", DAG_PATH)

    for mod in (deploy, export):
        assert mod.PRODUCTION_MODELS == environments["production"].model_names
        assert mod.STAGING_MODELS == environments["staging"].model_names
        assert mod.ENVIRONMENTS == list(environments)
    assert deploy.REPOSITORY_VOLUMES == {
        "triton_repository": environments["production"].repository_path,
        "triton_repository_staging": environments["staging"].repository_path,
    }

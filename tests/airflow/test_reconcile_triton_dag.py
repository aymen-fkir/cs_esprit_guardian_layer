"""Parse and structure tests for the `reconcile_triton` Airflow DAG (#145)."""

from __future__ import annotations

import pytest
from test_triton_export_dag import DAGS_DIR, load_dag

RECONCILE_DAG = DAGS_DIR / "reconcile_triton.py"


def test_reconcile_dag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.test")
    monkeypatch.setenv("GUARDIAN_SMTP_HOST", "smtp.real.test")
    monkeypatch.setenv("GUARDIAN_SMTP_PORT", "2525")
    monkeypatch.setenv("GUARDIAN_SMTP_SENDER", "alerts@real.test")
    monkeypatch.setenv("GUARDIAN_SMTP_USERNAME", "alerts-user")

    mod = load_dag(monkeypatch, "reconcile_triton_test", RECONCILE_DAG)

    assert mod.dag.kwargs["dag_id"] == "reconcile_triton"
    assert mod.dag.kwargs["schedule"] == "@hourly"
    assert mod.dag.kwargs["max_active_runs"] == 1
    assert mod.dag.kwargs["catchup"] is False
    # review: a failure email no matter which task fails (#146's callback)
    assert (
        mod.dag.kwargs["default_args"]["on_failure_callback"] is mod.send_failure_alert
    )

    options = mod.reconciled.kwargs
    assert [(m["Source"], m["Target"], m["ReadOnly"]) for m in options["mounts"]] == [
        ("airflow_training_secrets", "/app/secrets", True)
    ]
    env = options["environment"]
    assert env["MLFLOW_TRACKING_USERNAME"] == "airflow"
    assert env["GUARDIAN_LAYER_LOG"] == "INFO"
    assert env["GUARDIAN_LAYER_LOG_FORMAT"] == "json"
    assert env["GUARDIAN_SMTP_HOST"] == "smtp.real.test"
    assert env["GUARDIAN_SMTP_PORT"] == "2525"
    assert env["GUARDIAN_SMTP_SENDER"] == "alerts@real.test"
    assert env["GUARDIAN_SMTP_USERNAME"] == "alerts-user"
    assert not [key for key in env if key.startswith("SUPABASE")]

"""Parse and structure tests for the `triton_export` Airflow DAG (#144, #145)."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from guardian_layer.utils.helpers import find_project_root

ROOT = find_project_root(Path(__file__).parent)
assert ROOT is not None
DAGS_DIR = ROOT / "infra" / "airflow" / "dags"
DAG_PATH = DAGS_DIR / "triton_export.py"


@dataclass
class FakeOperator:
    task_id: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    downstream: list[FakeOperator] = field(default_factory=list)
    teardown_for: list[FakeOperator] = field(default_factory=list)
    fn: Callable[..., Any] | None = None
    args: tuple[Any, ...] = ()

    def __rshift__(self, other: FakeOperator) -> FakeOperator:
        self.downstream.append(other)
        return other

    def as_teardown(self, setups: FakeOperator) -> FakeOperator:
        self.teardown_for.append(setups)
        return self


@dataclass
class FakeParam:
    type: str
    enum: list[str] | None = None
    pattern: str | None = None
    default: str | None = None


class FakeDAG:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> FakeDAG:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def install_airflow_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    airflow_mod = ModuleType("airflow")
    airflow_mod.DAG = FakeDAG  # type: ignore[attr-defined]

    decorators_mod = ModuleType("airflow.decorators")

    def docker_decorator(**kwargs: Any) -> Callable[[Callable[..., Any]], Any]:
        def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            def call(*args: Any, **call_kwargs: Any) -> FakeOperator:
                return FakeOperator(
                    task_id=fn.__name__, kwargs=kwargs, fn=fn, args=args
                )

            call._raw_fn = fn  # type: ignore[attr-defined]
            return call

        return wrap

    task_ns = type("TaskNamespace", (), {"docker": staticmethod(docker_decorator)})()
    decorators_mod.task = task_ns  # type: ignore[attr-defined]

    models_mod = ModuleType("airflow.models")
    param_mod = ModuleType("airflow.models.param")
    param_mod.Param = FakeParam  # type: ignore[attr-defined]

    operators_mod = ModuleType("airflow.operators")
    python_mod = ModuleType("airflow.operators.python")
    python_mod.PythonOperator = lambda **kwargs: FakeOperator(  # type: ignore[attr-defined]
        task_id=kwargs["task_id"], kwargs=kwargs
    )
    trigger_mod = ModuleType("airflow.operators.trigger_dagrun")
    trigger_mod.TriggerDagRunOperator = lambda **kwargs: FakeOperator(  # type: ignore[attr-defined]
        task_id=kwargs["task_id"], kwargs=kwargs
    )

    pendulum_mod = ModuleType("pendulum")
    pendulum_mod.datetime = lambda *args, **kwargs: ("dt", args, kwargs)  # type: ignore[attr-defined]

    for name, mod in {
        "airflow": airflow_mod,
        "airflow.decorators": decorators_mod,
        "airflow.models": models_mod,
        "airflow.models.param": param_mod,
        "airflow.operators": operators_mod,
        "airflow.operators.python": python_mod,
        "airflow.operators.trigger_dagrun": trigger_mod,
        "pendulum": pendulum_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.syspath_prepend(str(DAGS_DIR))


def load_dag(
    monkeypatch: pytest.MonkeyPatch, module_name: str, path: Path = DAG_PATH
) -> ModuleType:
    install_airflow_stubs(monkeypatch)
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_triton_export_dag_parses_with_expected_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_S3_ENDPOINT_URL", "https://s3.mlflow.test")
    monkeypatch.setenv("MLFLOW_S3_REGION", "eu-west-1")
    monkeypatch.setenv("SUPABASE_S3_ENDPOINT", "https://s3.supabase.test")
    monkeypatch.setenv("SUPABASE_S3_REGION", "eu-central-1")

    mod = load_dag(monkeypatch, "triton_export_test_wiring")

    assert mod.dag.kwargs["dag_id"] == "triton_export"
    assert mod.dag.kwargs["max_active_runs"] == 1
    assert mod.dag.kwargs["schedule"] is None
    # review: a failure email no matter which task fails (#146's callback)
    assert (
        mod.dag.kwargs["default_args"]["on_failure_callback"] is mod.send_failure_alert
    )
    params = mod.dag.kwargs["params"]
    assert params["model_name"].enum == [
        "short_window",
        "long_window_24h",
        "staging_short_window",
    ]
    assert params["version"].pattern == "^[1-9][0-9]*$"
    assert params["environment"].enum == ["production", "staging"]
    assert params["environment"].default == "production"

    assert mod.start_triton.downstream == [mod.exported]
    assert mod.exported.downstream == [mod.stop_triton, mod.deployable]
    assert mod.deployable.downstream == [mod.trigger_deploy]
    assert mod.stop_triton.teardown_for == [mod.start_triton]

    env = mod.exported.kwargs["environment"]
    assert env["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert env["MLFLOW_TRACKING_USERNAME"] == "airflow"
    assert env["MLFLOW_S3_ENDPOINT_URL"] == "https://s3.mlflow.test"
    assert env["MLFLOW_S3_REGION"] == "eu-west-1"
    assert env["SUPABASE_S3_ENDPOINT"] == "https://s3.supabase.test"
    assert env["SUPABASE_S3_REGION"] == "eu-central-1"
    assert env["GUARDIAN_LAYER_LOG"] == "INFO"
    assert env["GUARDIAN_LAYER_LOG_FORMAT"] == "json"


def test_mark_deployable_runs_in_the_training_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = load_dag(monkeypatch, "triton_export_test_mark")

    options = mod.deployable.kwargs
    assert options["image"] == "guardian-training:local"
    assert options["mounts"][0]["Source"] == "airflow_training_secrets"
    assert options["mounts"][0]["ReadOnly"] is True
    assert options["environment"]["MLFLOW_TRACKING_USERNAME"] == "airflow"
    assert options["environment"]["GUARDIAN_LAYER_LOG"] == "INFO"
    assert options["environment"]["GUARDIAN_LAYER_LOG_FORMAT"] == "json"
    assert mod.deployable.args == ("{{ params.model_name }}", "{{ params.version }}")


def test_trigger_deploy_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = load_dag(monkeypatch, "triton_export_test_trigger")

    kwargs = mod.trigger_deploy.kwargs
    assert kwargs["trigger_dag_id"] == "deploy_model"
    assert kwargs["trigger_run_id"] == (
        "deploy__{{ params.environment }}__{{ params.model_name }}"
        "__v{{ params.version }}"
    )
    assert kwargs["wait_for_completion"] is False
    assert kwargs["skip_when_already_exists"] is True
    assert kwargs["conf"] == {
        "model_name": "{{ params.model_name }}",
        "version": "{{ params.version }}",
        "environment": "{{ params.environment }}",
    }


def test_triton_export_dag_falls_back_to_supabase_s3_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_S3_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("MLFLOW_S3_REGION", raising=False)
    monkeypatch.setenv("SUPABASE_S3_ENDPOINT", "https://s3.supabase.test")
    monkeypatch.setenv("SUPABASE_S3_REGION", "eu-central-1")

    mod = load_dag(monkeypatch, "triton_export_test_fallback")
    env = mod.exported.kwargs["environment"]
    assert env["MLFLOW_S3_ENDPOINT_URL"] == "https://s3.supabase.test"
    assert env["MLFLOW_S3_REGION"] == "eu-central-1"
    assert env["SUPABASE_S3_ENDPOINT"] == "https://s3.supabase.test"
    assert env["SUPABASE_S3_REGION"] == "eu-central-1"
    assert env["GUARDIAN_LAYER_LOG"] == "INFO"
    assert env["GUARDIAN_LAYER_LOG_FORMAT"] == "json"

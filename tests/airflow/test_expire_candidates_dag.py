"""Wiring test for the `expire_candidates` Airflow DAG (#142), with Airflow stubbed."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from guardian_layer.utils.helpers import find_project_root

ROOT = find_project_root(Path(__file__).parent)
assert ROOT is not None
DAG_PATH = ROOT / "infra" / "airflow" / "dags" / "expire_candidates.py"


class FakeDAG:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> FakeDAG:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class FakeDockerTask:
    """What `@task.docker(...)` returns: keeps the options and counts DAG calls."""

    def __init__(self, options: dict[str, Any], body: Any) -> None:
        self.options = options
        self.body = body
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1


class FakeDockerDecorator:
    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options

    def __call__(self, body: Any) -> FakeDockerTask:
        return FakeDockerTask(self.options, body)


class FakeTaskNamespace:
    def docker(self, **options: Any) -> FakeDockerDecorator:
        return FakeDockerDecorator(options)


def fake_pendulum_datetime(*args: object, **kwargs: object) -> tuple[object, ...]:
    return args


@pytest.fixture
def dag_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    airflow_mod = ModuleType("airflow")
    airflow_mod.DAG = FakeDAG  # type: ignore[attr-defined]
    decorators_mod = ModuleType("airflow.decorators")
    decorators_mod.task = FakeTaskNamespace()  # type: ignore[attr-defined]
    pendulum_mod = ModuleType("pendulum")
    pendulum_mod.datetime = fake_pendulum_datetime  # type: ignore[attr-defined]
    for name, module in {
        "airflow": airflow_mod,
        "airflow.decorators": decorators_mod,
        "pendulum": pendulum_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("expire_candidates_dag", DAG_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dag_runs_hourly_without_overlap(dag_module: ModuleType) -> None:
    kwargs = dag_module.dag.kwargs
    assert kwargs["dag_id"] == "expire_candidates"
    assert kwargs["schedule"] == "@hourly"
    assert kwargs["max_active_runs"] == 1
    assert kwargs["catchup"] is False


def test_docker_task_wiring(dag_module: ModuleType) -> None:
    task = dag_module.expire_candidates
    assert task.calls == 1
    options = task.options
    assert options["task_id"] == "expire_candidates"
    assert options["image"] == "guardian-training:local"
    assert options["working_dir"] == "/app"
    # tags only, no artifacts or datasets: the MLflow login is all the task needs
    assert options["environment"] == {
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        "MLFLOW_TRACKING_USERNAME": "airflow",
    }
    (mount,) = options["mounts"]
    assert mount["Target"] == "/app/secrets"
    assert mount["ReadOnly"] is True
    # a library call, not a command line (lead, PR #177)
    assert "command" not in options

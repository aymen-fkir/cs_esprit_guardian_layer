"""Wiring tests for train_short_models / train_long_models (#146)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from guardian_layer.utils.helpers import find_project_root

_ROOT = find_project_root(Path(__file__).parent)
assert _ROOT is not None
ROOT: Path = _ROOT
DAGS_DIR = ROOT / "infra" / "airflow" / "dags"
DAG_PATH = DAGS_DIR / "training_notebooks.py"


class FakeDAG:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.tasks: dict[str, FakeTask] = {}
        self.groups: dict[str, FakeTask] = {}


class FakeTask:
    def __init__(self, options: dict[str, Any] | None = None, body: Any = None) -> None:
        self.options = options or {}
        self.body = body
        self.calls: list[Any] = []

    def __call__(self, *args: Any, **kwargs: Any) -> FakeTask:
        self.calls.append(("call", args, kwargs))
        return self

    def expand(self, **kwargs: Any) -> FakeTask:
        self.calls.append(("expand", kwargs))
        return self

    def partial(self, **kwargs: Any) -> FakeTask:
        self.calls.append(("partial", kwargs))
        return self


class FakeDockerDecorator:
    def __init__(self, options: dict[str, Any], registry: dict[str, FakeTask]) -> None:
        self.options = options
        self._registry = registry

    def __call__(self, body: Any) -> FakeTask:
        task = FakeTask(self.options, body=body)
        task_id = self.options.get("task_id") or body.__name__
        self._registry[task_id] = task
        return task


class FakeTaskDecorator:
    def __init__(
        self, registry: dict[str, FakeTask], options: dict[str, Any] | None = None
    ) -> None:
        self.options = options or {}
        self._registry = registry

    def __call__(self, body: Any = None, **options: Any):
        if body is None:
            merged = {**self.options, **options}

            def wrap(fn: Any) -> FakeTask:
                task = FakeTask(merged, body=fn)
                task_id = merged.get("task_id") or fn.__name__
                self._registry[task_id] = task
                return task

            return wrap
        task = FakeTask(self.options, body=body)
        self._registry[body.__name__] = task
        return task


class FakeTaskNamespace(FakeTaskDecorator):
    def docker(self, **options: Any) -> FakeDockerDecorator:
        return FakeDockerDecorator(options, self._registry)


class FakeTaskGroupDecorator:
    def __init__(self, registry: dict[str, FakeTask], options: dict[str, Any]) -> None:
        self.options = options
        self._registry = registry

    def __call__(self, body: Any) -> Any:
        group = FakeTask(self.options, body=body)
        group_id = self.options.get("group_id") or body.__name__
        self._registry[group_id] = group

        def invoke(*args: Any, **kwargs: Any) -> FakeTask:
            return group(*args, **kwargs)

        invoke.partial = group.partial  # type: ignore[attr-defined]
        invoke.expand = group.expand  # type: ignore[attr-defined]
        invoke.body = body  # type: ignore[attr-defined]
        return invoke


def fake_pendulum_datetime(*args: object, **kwargs: object) -> tuple[object, ...]:
    return args


def _load_dag_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    airflow_mod = ModuleType("airflow")
    decorators_mod = ModuleType("airflow.decorators")
    exceptions_mod = ModuleType("airflow.exceptions")
    utils_mod = ModuleType("airflow.utils")
    trigger_rule_mod = ModuleType("airflow.utils.trigger_rule")

    class FakeTriggerRule:
        ALL_SUCCESS = "all_success"
        ALL_DONE = "all_done"

    trigger_rule_mod.TriggerRule = FakeTriggerRule  # type: ignore[attr-defined]

    current_dag: list[FakeDAG] = []

    def active_tasks() -> dict[str, FakeTask]:
        return current_dag[-1].tasks

    def active_groups() -> dict[str, FakeTask]:
        return current_dag[-1].groups

    class DynamicTaskNamespace(FakeTaskNamespace):
        def __init__(self) -> None:
            super().__init__({})

        def __call__(self, body: Any = None, **options: Any):
            self._registry = active_tasks()
            return super().__call__(body, **options)

        def docker(self, **options: Any) -> FakeDockerDecorator:
            return FakeDockerDecorator(options, active_tasks())

    def task_group_decorator(**options: Any) -> FakeTaskGroupDecorator:
        return FakeTaskGroupDecorator(active_groups(), options)

    def dag_decorator(**kwargs: Any):
        def wrap(fn: Any) -> Any:
            def factory(*_a: Any, **_k: Any) -> FakeDAG:
                dag = FakeDAG(**kwargs)
                current_dag.append(dag)
                try:
                    fn()
                    # Also execute the task_group body once to register inner tasks
                    for group in list(dag.groups.values()):
                        if group.body is not None:
                            group.body(
                                {"horizon": "short", "model_name": "short_window"},
                                "abc123",
                            )
                finally:
                    current_dag.pop()
                return dag

            return factory

        return wrap

    decorators_mod.dag = dag_decorator  # type: ignore[attr-defined]
    decorators_mod.task = DynamicTaskNamespace()  # type: ignore[attr-defined]
    decorators_mod.task_group = task_group_decorator  # type: ignore[attr-defined]
    exceptions_mod.AirflowSkipException = type(  # type: ignore[attr-defined]
        "AirflowSkipException", (Exception,), {}
    )
    pendulum_mod = ModuleType("pendulum")
    pendulum_mod.datetime = fake_pendulum_datetime  # type: ignore[attr-defined]
    docker_types = ModuleType("docker.types")
    docker_types.Mount = lambda **kwargs: SimpleNamespace(**kwargs)  # type: ignore[attr-defined]
    docker_mod = ModuleType("docker")

    monkeypatch.setitem(sys.modules, "airflow", airflow_mod)
    monkeypatch.setitem(sys.modules, "airflow.decorators", decorators_mod)
    monkeypatch.setitem(sys.modules, "airflow.exceptions", exceptions_mod)
    monkeypatch.setitem(sys.modules, "airflow.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "airflow.utils.trigger_rule", trigger_rule_mod)
    monkeypatch.setitem(sys.modules, "pendulum", pendulum_mod)
    monkeypatch.setitem(sys.modules, "docker", docker_mod)
    monkeypatch.setitem(sys.modules, "docker.types", docker_types)
    monkeypatch.syspath_prepend(str(DAGS_DIR))

    alerts_path = DAGS_DIR / "training_alerts.py"
    alerts_spec = importlib.util.spec_from_file_location("training_alerts", alerts_path)
    assert alerts_spec is not None and alerts_spec.loader is not None
    alerts_mod = importlib.util.module_from_spec(alerts_spec)
    sys.modules["training_alerts"] = alerts_mod
    alerts_spec.loader.exec_module(alerts_mod)

    spec = importlib.util.spec_from_file_location("training_notebooks_dag", DAG_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dag_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("GUARDIAN_CONFIG", str(ROOT / "config" / "settings.yaml"))
    monkeypatch.setenv("GUARDIAN_SMTP_HOST", "smtp.staging.internal")
    monkeypatch.setenv("GUARDIAN_SMTP_PORT", "2525")
    return _load_dag_module(monkeypatch)


def test_both_dags_created(dag_module: ModuleType) -> None:
    assert dag_module.train_short_models.kwargs["dag_id"] == "train_short_models"
    assert dag_module.train_long_models.kwargs["dag_id"] == "train_long_models"


def test_schedules_and_retries_for_both_dags(dag_module: ModuleType) -> None:
    short = dag_module.train_short_models.kwargs
    long = dag_module.train_long_models.kwargs
    assert short["schedule"] == "0 2 * * *"
    assert long["schedule"] == "0 3 * * *"
    for cfg in (short, long):
        assert cfg["catchup"] is False
        assert cfg["max_active_runs"] == 1
        assert cfg["default_args"]["retries"] == 3
        assert cfg["default_args"]["retry_delay"] == timedelta(seconds=60)
        assert cfg["default_args"]["retry_exponential_backoff"] is True
        assert cfg["default_args"]["on_failure_callback"] is not None


def test_retry_delay_is_configurable_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARDIAN_CONFIG", str(ROOT / "config" / "settings.yaml"))
    monkeypatch.setenv("GUARDIAN_TRAINING_RETRY_DELAY_SECONDS", "120")
    module = _load_dag_module(monkeypatch)
    assert module.RETRY_DELAY == timedelta(seconds=120)
    assert module.train_short_models.kwargs["default_args"]["retry_delay"] == timedelta(
        seconds=120
    )


def test_models_expand_one_per_horizon(dag_module: ModuleType) -> None:
    assert dag_module.MODELS["short"] == [
        {"horizon": "short", "model_name": "short_window"}
    ]
    assert dag_module.MODELS["long"] == [
        {"horizon": "long", "model_name": "long_window_24h"}
    ]


def test_mapped_task_group_wiring_and_trigger_rules(dag_module: ModuleType) -> None:
    dag = dag_module.train_short_models
    group = dag.groups["model"]
    assert [call[0] for call in group.calls] == ["partial", "expand"]
    assert group.calls[1][1] == {"model": dag_module.MODELS["short"]}

    assert set(dag.tasks) == {
        "source_commit",
        "build_dataset",
        "require_dataset",
        "train_and_publish",
        "compare_gate",
    }
    for task_id in (
        "build_dataset",
        "require_dataset",
        "train_and_publish",
        "compare_gate",
    ):
        assert dag.tasks[task_id].options["trigger_rule"] == "all_success"

    # Heavy tasks run in guardian-training:local as MLflow 'airflow' user
    for task_id in ("build_dataset", "train_and_publish", "compare_gate"):
        opts = dag.tasks[task_id].options
        assert opts["image"] == "guardian-training:local"
        assert opts["retries"] == 3
        assert opts["retry_exponential_backoff"] is True
        assert opts["environment"]["MLFLOW_TRACKING_USERNAME"] == "airflow"
        assert opts["environment"]["GUARDIAN_BUILD_END_TIME"] == (
            "{{ data_interval_end.isoformat() }}"
        )
        assert opts["environment"]["GUARDIAN_BUILD_START_TIME"] == (
            "{{ data_interval_start.isoformat() }}"
        )
        assert opts["environment"]["GUARDIAN_SMTP_HOST"] == "smtp.staging.internal"
        assert opts["environment"]["GUARDIAN_SMTP_PORT"] == "2525"

    # require_dataset never retries and skips on ok=False
    req = dag.tasks["require_dataset"]
    assert req.options["retries"] == 0
    skip_cls = sys.modules["airflow.exceptions"].AirflowSkipException
    with pytest.raises(skip_cls):
        req.body({"ok": False, "detail": "insufficient data"})
    ok_payload = {"ok": True, "uri": "s3://datasets/short/x.parquet"}
    assert req.body(ok_payload) == ok_payload

"""ValidationContainer: start / wait-until-ready / stop of triton-validate (#144).

The module lives next to the DAG (the Airflow image does not install
guardian_layer), so it is loaded by file path.
"""

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import httpx
import pytest
from docker.errors import NotFound

from guardian_layer.utils.helpers import find_project_root

ROOT = find_project_root(Path(__file__).parent)
assert ROOT is not None
MODULE_PATH = ROOT / "infra" / "airflow" / "dags" / "triton_validation.py"
READY_URL = "http://triton-validate:8000/v2/health/ready"


def load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("triton_validation", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validation = load_module()


@dataclass
class FakeContainer:
    calls: list[str] = field(default_factory=list)

    def start(self) -> None:
        self.calls.append("start")

    def stop(self) -> None:
        self.calls.append("stop")


@dataclass
class FakeContainers:
    container: FakeContainer | None

    def get(self, name: str) -> FakeContainer:
        if self.container is None:
            raise NotFound(f"No such container: {name}")
        return self.container


@dataclass
class FakeDocker:
    containers: FakeContainers


@dataclass
class FakeSleep:
    slept: list[float] = field(default_factory=list)

    def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)


@dataclass
class ReadyAnswers:
    """Answers the ready URL from a script: an int status or an exception."""

    script: list[int | Exception]
    hits: int = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        answer = self.script[min(self.hits, len(self.script) - 1)]
        self.hits += 1
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, request=request)


def build(
    container: FakeContainer | None,
    answers: ReadyAnswers,
    sleep: FakeSleep | None = None,
):  # -> ValidationContainer (loaded by path, so no static type)
    return validation.ValidationContainer(
        FakeDocker(FakeContainers(container)),
        "triton-validate",
        READY_URL,
        httpx.Client(transport=httpx.MockTransport(answers)),
        ready_timeout_s=120.0,
        poll_s=2.0,
        sleep=sleep or FakeSleep(),
    )


def test_start_starts_then_waits_until_ready() -> None:
    container, answers = FakeContainer(), ReadyAnswers([503, 503, 200])
    build(container, answers).start()
    assert container.calls == ["start"]
    assert answers.hits == 3


def test_start_counts_connection_errors_as_not_ready() -> None:
    refused = httpx.ConnectError("connection refused")
    container, answers = FakeContainer(), ReadyAnswers([refused, 200])
    build(container, answers).start()
    assert container.calls == ["start"]
    assert answers.hits == 2


def test_start_raises_and_stops_when_not_ready_in_time() -> None:
    # the teardown is skipped when its setup fails, so start() must stop Triton
    container = FakeContainer()
    helper = build(container, ReadyAnswers([503]))
    with pytest.raises(validation.TritonNotReadyError, match="triton-validate"):
        helper.start()
    assert container.calls == ["start", "stop"]


def test_start_says_how_to_create_a_missing_container() -> None:
    helper = build(None, ReadyAnswers([200]))
    with pytest.raises(
        validation.TritonContainerMissingError,
        match=(
            "docker compose -f compose/services/compose.triton-staging.yml "
            "create triton-validate"
        ),
    ):
        helper.start()


def test_stop_stops_the_container() -> None:
    container = FakeContainer()
    build(container, ReadyAnswers([200])).stop()
    assert container.calls == ["stop"]


def test_ready_poll_uses_poll_interval() -> None:
    sleep = FakeSleep()
    build(FakeContainer(), ReadyAnswers([503, 503, 200]), sleep).start()
    assert sleep.slept == [2.0, 2.0]


def test_ready_poll_gives_up_after_timeout_worth_of_polls() -> None:
    sleep, answers = FakeSleep(), ReadyAnswers([503])
    with pytest.raises(validation.TritonNotReadyError):
        build(FakeContainer(), answers, sleep).start()
    assert answers.hits == 61  # 120 s / 2 s polls, plus the first try
    assert sum(sleep.slept) == 120.0

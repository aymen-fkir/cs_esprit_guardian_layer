"""Live-path latency guard (#134): the research speed-up must not slow the live path.

Compare against a baseline saved before the change:
``pytest tests/pipelines/test_live_latency.py --benchmark-compare
--benchmark-compare-fail=min:5%``. The minimum, over a pinned number of rounds: on a
busy machine the mean swings by more than 5% between identical runs.
"""

import math
from typing import Any

from message_factory import make_message_dict
from pytest_benchmark.fixture import BenchmarkFixture

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import Sensor


def live_messages(sensors: int, seconds: int) -> list[dict[str, Any]]:
    """One message per sensor per second, each with metadata, at its own point."""
    return [
        make_message_dict(
            f"water_level-{sensor:02d}",
            10.0 + math.sin(second / 3 + sensor) + 0.01 * sensor,
            second,
            lat=36.79 + 0.001 * sensor,
            lon=10.18 + 0.001 * sensor,
        )
        for sensor in range(sensors)
        for second in range(seconds)
    ]


def build_sensors(messages: list[dict[str, Any]]) -> list[Sensor]:
    """The readings as the live consumer builds them: Sensor.model_validate."""
    return [Sensor.model_validate(message) for message in messages]


def test_live_sensor_construction(benchmark: BenchmarkFixture) -> None:
    messages = live_messages(sensors=50, seconds=20)  # 1,000 messages
    readings = benchmark.pedantic(
        build_sensors, args=(messages,), rounds=200, warmup_rounds=10
    )
    assert len(readings) == 1000


def test_live_process_window(benchmark: BenchmarkFixture) -> None:
    window = build_sensors(live_messages(sensors=20, seconds=20))
    preprocessor, decompose = PreProcess("none"), Decompose()
    rows = benchmark.pedantic(
        process_window,
        args=(preprocessor, decompose, "none", window),
        rounds=200,
        warmup_rounds=10,
    )
    assert len(rows) == 20

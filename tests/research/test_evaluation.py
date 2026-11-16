"""Evaluation and latency helpers moved out of the notebook (#134)."""

from pathlib import Path

import numpy as np
import pytest

from guardian_layer.utils.schema import Sensor
from mocks.data_generator.telemetry_generator import generate
from research.shared import evaluation
from research.shared.evaluation import (
    base,
    benchmark_main,
    default_model_dir,
    evaluate_main,
    longest_run,
    ms,
    rule_flags,
    sensor_windows,
    share,
)
from research.shared.paths import research_root
from research.shared.settings import get_research_settings


def test_share_is_nan_without_rows() -> None:
    flagged = np.array([True, False])
    assert np.isnan(share(flagged, np.array([False, False])))
    assert share(flagged, np.array([True, True])) == 0.5


def test_base_metrics() -> None:
    truth = np.array([True, True, False, False])
    flagged = np.array([True, False, True, False])
    assert base(truth, flagged) == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "false_alarms": 0.5,
    }


def test_longest_run() -> None:
    assert longest_run(np.array([1.0, 1.0, 2.0, 2.0, 2.0, 1.0])) == 3


def test_ms_is_in_milliseconds() -> None:
    assert ms([0.001, 0.003], 50) == pytest.approx(2.0)


def test_default_model_dir_is_under_the_root() -> None:
    assert default_model_dir() == research_root() / "models" / "anomaly_baseline"


def test_sensor_windows_and_rules_on_generator_data() -> None:
    telemetry, labels = generate(seed=0, sensors=10, duration=60, anomaly_rate=0.05)
    readings = [Sensor.model_validate(message) for message in telemetry]
    windows = sensor_windows(readings, labels)
    assert len(windows) >= 3
    assert sum(len(window) for window, _ in windows) == len(readings)
    window, _ = windows[0]
    assert set(rule_flags(window)) == {reading.sensor_id for reading in window}


def test_evaluate_main_exits_without_a_model(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no model in"):
        evaluate_main(tmp_path)


def test_benchmark_main_runs_on_a_stand_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = get_research_settings()
    small = settings.model_copy(
        update={
            "evaluation": settings.evaluation.model_copy(
                update={"sensor_counts": (10,), "warmup": 0, "repeats": 1}
            )
        }
    )
    # a one-off patch of the settings getter: a smaller run, same code path
    monkeypatch.setattr(evaluation, "get_research_settings", lambda: small)
    benchmark_main(tmp_path)
    assert "stand-in" in capsys.readouterr().out

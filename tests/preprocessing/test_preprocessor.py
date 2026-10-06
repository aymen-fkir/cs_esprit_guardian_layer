import math
import sys
import tracemalloc
from pathlib import Path

import pytest
from message_factory import make_message

from guardian_layer.preprocessing import DEFAULT_METHOD, Preprocessor, feature_keys

# mocks/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mocks.telemetry_generator import generate  # noqa: E402


def test_every_sensor_of_a_generated_window_gets_every_feature():
    telemetry, _ = generate(seed=1, sensors=8, duration=20)
    features = Preprocessor().process(telemetry)
    assert set(features) == {message["sensor_id"] for message in telemetry}
    for sensor_features in features.values():
        assert tuple(sensor_features) == feature_keys(DEFAULT_METHOD)
        assert all(math.isfinite(value) for value in sensor_features.values())


@pytest.mark.parametrize("method", ["none", "fft", "haar"])
def test_method_selects_the_decoupling_keys(method):
    window = [make_message(second=s, value=10.0 + s) for s in range(8)]
    features = Preprocessor(method).process(window)
    assert tuple(features["water_level-01"]) == feature_keys(method)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        Preprocessor("magic")


def test_duplicates_are_counted_not_double_used():
    first = make_message(second=0, value=10.0)
    window = [first, make_message(second=1, value=20.0), dict(first)]
    features = Preprocessor().process(window)["water_level-01"]
    assert features["duplicate_count"] == 1
    assert features["sample_count"] == 2


def test_message_without_metadata_still_gets_features():
    window = [
        make_message("bare", value=v, second=s, with_metadata=False)
        for s, v in enumerate([1.0, 2.0, 3.0, 4.0])
    ]
    features = Preprocessor().process(window)["bare"]
    assert features["has_range"] == 0.0  # z-scored
    assert features["replay_count"] == 0.0
    assert features["neighbor_count"] == 0.0


def test_spoofed_sensor_has_the_largest_spatial_delta():
    window = []
    for i in range(4):
        value = 80.0 if i == 0 else 50.0
        for second in range(5):
            window.append(
                make_message(
                    f"water_level-0{i}",
                    value=value,
                    second=second,
                    lat=36.79 + i / 1000,
                )
            )
    features = Preprocessor().process(window)
    deltas = {sid: abs(f["spatial_delta_mean"]) for sid, f in features.items()}
    assert max(deltas, key=deltas.__getitem__) == "water_level-00"


def test_year_old_message_without_metadata_gives_finite_features_in_bounded_memory():
    window = [make_message(second=s, value=10.0 + s) for s in range(8)]
    old = make_message(value=99.0, with_metadata=False)
    old["timestamp"] = "2025-10-02T00:00:00Z"
    window.insert(4, old)
    tracemalloc.start()
    features = Preprocessor().process(window)["water_level-01"]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # memory, not wall time, so the check is deterministic: an unbounded 1 s grid
    # over a year is 31.5 M points (~250 MB per array)
    assert peak < 10_000_000
    assert all(math.isfinite(value) for value in features.values())


def test_nan_reading_leaves_every_feature_of_every_sensor_finite():
    window = [
        make_message(sensor_id, value=10.0 + s, second=s)
        for sensor_id in ("water_level-01", "water_level-02")
        for s in range(6)
    ]
    window[2]["value"] = float("nan")
    features = Preprocessor().process(window)
    assert set(features) == {"water_level-01", "water_level-02"}
    for sensor_features in features.values():
        assert all(math.isfinite(value) for value in sensor_features.values())

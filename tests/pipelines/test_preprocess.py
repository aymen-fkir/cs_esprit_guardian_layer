import math
import sys
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from message_factory import make_message

from guardian_layer.pipelines.preprocess import PreProcess, SensorSummary
from guardian_layer.utils.config import get_settings

# mocks/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mocks.telemetry_generator import generate  # noqa: E402

SECONDS = np.arange(16, dtype=float)
CONFIG = get_settings().preprocess


def orders(*packet_orders: int) -> list[dict]:
    """One sensor's messages arriving with these packet_orders, in this order."""
    return [
        make_message(second=i, packet_order=order)
        for i, order in enumerate(packet_orders)
    ]


def summary(sensor_id, mean=0.5, last=0.5, lat=36.79, lon=10.18, cluster="water"):
    return SensorSummary(sensor_id, cluster, lat, lon, mean, last)


# --- decoupling ---------------------------------------------------------------


@pytest.mark.parametrize("method", ["fft", "haar", "db4", "ssa"])
@pytest.mark.parametrize("value", [0.5, 0.1])
def test_constant_signal_has_no_component_energy(method, value):
    features = PreProcess().decompose(np.full(16, value), method)
    assert all(value == 0.0 for value in features.values())


@pytest.mark.parametrize("method", list(CONFIG.method_keys))
def test_keys_are_fixed_per_method_even_with_too_few_samples(method):
    short = PreProcess().decompose(np.array([0.1, 0.9]), method)
    assert tuple(short) == CONFIG.method_keys[method]
    assert (
        tuple(PreProcess().decompose(np.sin(SECONDS), method))
        == CONFIG.method_keys[method]
    )


def test_decompose_rejects_an_unknown_method():
    with pytest.raises(ValueError):
        PreProcess().decompose(SECONDS, "wavelet9000")


def test_fft_puts_slow_and_fast_signals_in_different_bands():
    slow = PreProcess().decompose(np.sin(2 * np.pi * SECONDS / 16), "fft")
    fast = PreProcess().decompose(
        np.where(SECONDS % 2 == 0, 1.0, -1.0), "fft"
    )  # Nyquist
    assert slow["fft_low"] > 0.9
    assert fast["fft_high"] > 0.9
    assert fast["fft_peak"] == pytest.approx(1.0)


def test_haar_spots_a_single_spike():
    smooth = np.linspace(0.3, 0.5, 16)
    spiky = smooth.copy()
    spiky[9] += 0.5
    assert PreProcess().decompose(spiky, "haar")["haar_d1_max_abs"] > 0.3
    assert PreProcess().decompose(smooth, "haar")["haar_d1_max_abs"] < 0.01


@pytest.mark.parametrize("value", [0.1, 0.7])
def test_fft_ignores_rounding_noise_on_a_constant_signal(value):
    features = PreProcess().decompose(np.full(7, value), "fft")
    assert all(feature == 0.0 for feature in features.values())


def test_db4_spots_a_single_spike():
    smooth = np.linspace(0.3, 0.5, 16)
    spiky = smooth.copy()
    spiky[9] += 0.5
    spike = PreProcess().decompose(spiky, "db4")["db4_d1_max_abs"]
    assert spike > 0.25
    assert PreProcess().decompose(smooth, "db4")["db4_d1_max_abs"] < spike / 4


def test_db4_fills_only_the_levels_a_short_window_has():
    features = PreProcess().decompose(
        np.array([0.1, 0.4, 0.2, 0.9, 0.3]), "db4"
    )  # last 4 used
    assert features["db4_d1_energy"] > 0
    assert features["db4_d3_energy"] == 0.0


def test_ssa_shares_sum_to_one_and_separate_noise_from_smooth_signals():
    smooth = PreProcess().decompose(np.linspace(0.3, 0.5, 16), "ssa")
    noisy = PreProcess().decompose(np.random.default_rng(0).normal(size=16), "ssa")
    for features in (smooth, noisy):
        shares = features["ssa_trend"] + features["ssa_oscillation"]
        assert shares + features["ssa_noise"] == pytest.approx(1.0)
    assert smooth["ssa_noise"] < 0.01
    assert noisy["ssa_noise"] > 0.3


def test_db4_ignores_a_steady_trend():
    features = PreProcess().decompose(np.linspace(0.0, 1.0, 16), "db4")
    assert features["db4_d1_max_abs"] < 0.01
    assert features["db4_d2_energy"] < 0.01


# --- deduplication ------------------------------------------------------------


def test_duplicate_is_dropped_and_counted():
    first = make_message(second=0)
    unique, counters = PreProcess().deduplicate(
        [first, make_message(second=1), dict(first)]
    )
    assert len(unique) == 2
    assert unique[0] is first
    assert counters["water_level-01"]["duplicate_count"] == 1


def test_messages_without_metadata_dedup_on_exact_content():
    repeat = make_message(second=0, with_metadata=False)
    changed = make_message(second=0, value=99.0, with_metadata=False)
    unique, counters = PreProcess().deduplicate([repeat, dict(repeat), changed])
    assert unique == [repeat, changed]
    assert counters["water_level-01"] == {
        "duplicate_count": 1.0,
        "out_of_order_count": 0.0,
        "replay_count": 0.0,
        "packet_gap_max": 0.0,
    }


def test_small_step_back_is_out_of_order():
    _, counters = PreProcess().deduplicate(orders(1, 2, 4, 3))
    assert counters["water_level-01"]["out_of_order_count"] == 1
    assert counters["water_level-01"]["replay_count"] == 0
    assert counters["water_level-01"]["packet_gap_max"] == 0


def test_far_step_back_is_a_replay_and_does_not_fake_a_gap():
    window = orders(10, 11, 12, 3)
    unique, counters = PreProcess().deduplicate(window)
    assert unique == window[:3]  # the replay's stale value stays out of the series
    assert counters["water_level-01"]["replay_count"] == 1
    assert counters["water_level-01"]["out_of_order_count"] == 0
    assert counters["water_level-01"]["packet_gap_max"] == 0


def test_largest_missing_run_is_the_packet_gap():
    _, counters = PreProcess().deduplicate(orders(1, 2, 6, 7, 9))
    assert counters["water_level-01"]["packet_gap_max"] == 3


def test_every_sensor_gets_every_counter():
    window = [make_message("a"), make_message("b", with_metadata=False)]
    _, counters = PreProcess().deduplicate(window)
    assert set(counters) == {"a", "b"}
    for counts in counters.values():
        assert tuple(counts) == CONFIG.counter_keys


# --- value features -----------------------------------------------------------


def test_series_is_sorted_by_time():
    late, early = make_message(second=5, value=2.0), make_message(second=1, value=1.0)
    times, values = PreProcess().sensor_series([late, early])
    assert times[1] - times[0] == 4
    assert values.tolist() == [1.0, 2.0]


def test_own_range_wins():
    own = make_message(lower_range=0.0, upper_range=10.0)
    peer = make_message("water_level-02", lower_range=0.0, upper_range=500.0)
    assert PreProcess().find_range([own], [own, peer]) == (0.0, 10.0)


def test_range_falls_back_to_the_cluster_then_to_none():
    no_range = make_message(lower_range=None, upper_range=None)
    peer = make_message("water_level-02", lower_range=0.0, upper_range=500.0)
    assert PreProcess().find_range([no_range], [no_range, peer]) == (0.0, 500.0)
    assert PreProcess().find_range([no_range], [no_range]) is None


def test_range_scaling_maps_the_range_to_zero_one():
    values = np.array([0.0, 50.0, 100.0, 150.0])
    assert PreProcess().normalize(values, (0.0, 100.0)).tolist() == [0.0, 0.5, 1.0, 1.5]


def test_without_range_values_are_z_scored():
    scaled = PreProcess().normalize(np.array([1.0, 2.0, 3.0]), None)
    assert scaled.mean() == pytest.approx(0.0)
    assert scaled.std() == pytest.approx(1.0)
    assert PreProcess().normalize(np.array([4.0, 4.0]), None).tolist() == [0.0, 0.0]


def test_resample_fills_gaps_on_a_one_second_grid():
    resampled = PreProcess().resample(np.array([0.0, 3.0]), np.array([0.0, 3.0]))
    assert resampled.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_resample_grid_is_bounded_by_an_old_timestamp():
    resampled = PreProcess().resample(
        np.array([0.0, 31_536_000.0]), np.array([0.0, 1.0])
    )
    assert len(resampled) <= 21


def test_stuck_series_is_flat():
    times = np.arange(6, dtype=float)
    features = PreProcess().value_features(times, np.full(6, 0.4), has_range=True)
    assert features["flatline_ratio"] == 1.0
    assert features["rate_of_change_max_abs"] == 0.0
    assert features["has_range"] == 1.0


def test_jump_gives_a_high_rate_of_change():
    times = np.arange(6, dtype=float)
    values = np.array([0.4, 0.4, 0.4, 0.9, 0.4, 0.4])
    features = PreProcess().value_features(times, values, has_range=True)
    assert features["rate_of_change_max_abs"] == pytest.approx(0.5)
    assert features["rolling_variance_max"] > 0


def test_features_always_have_the_same_keys():
    empty = PreProcess().value_features(np.array([]), np.array([]), has_range=False)
    single = PreProcess().value_features(
        np.array([0.0]), np.array([0.5]), has_range=False
    )
    assert tuple(empty) == tuple(single) == CONFIG.value_keys
    assert single["sample_count"] == 1.0
    assert single["rate_of_change_mean_abs"] == 0.0


def test_constant_values_without_range_normalize_to_zero_despite_rounding():
    for value in (0.1, 0.7, 3.3, 12.34):
        for count in (3, 6):
            constant = np.full(count, value)
            assert PreProcess().normalize(constant, None).tolist() == [0.0] * count


# --- messages -----------------------------------------------------------------


def test_naive_timestamp_is_read_as_utc():
    expected = datetime(2026, 10, 2, tzinfo=UTC).timestamp()
    naive = {"timestamp": "2026-10-02T00:00:00"}
    zulu = {"timestamp": "2026-10-02T00:00:00Z"}
    assert PreProcess().timestamp_seconds(naive) == expected
    assert PreProcess().timestamp_seconds(zulu) == expected


# --- spatial ------------------------------------------------------------------


def test_location_skips_messages_without_coordinates():
    messages = [make_message(lat=None, lon=None), make_message(lat=1.0, lon=2.0)]
    assert PreProcess().location(messages) == (1.0, 2.0)
    assert PreProcess().location([make_message(with_metadata=False)]) == (None, None)


def test_neighbors_are_the_five_nearest_in_the_cluster():
    center = summary("center")
    peers = [summary(f"p{i}", lat=36.79 + i * 0.001) for i in range(1, 8)]
    other_cluster = summary("far", lat=36.79, cluster="rain")
    chosen = PreProcess().neighbors(center, [center, *peers, other_cluster])
    assert [peer.sensor_id for peer in chosen] == ["p1", "p2", "p3", "p4", "p5"]


def test_without_coordinates_the_whole_cluster_is_used():
    lost = summary("lost", lat=None, lon=None)
    peers = [summary(f"p{i}", lat=36.79 + i) for i in range(1, 8)]
    assert len(PreProcess().neighbors(lost, [lost, *peers])) == 7


def test_spoofed_sensor_stands_out_from_its_neighbours():
    normal = [summary(f"p{i}", mean=0.5, last=0.5) for i in range(3)]
    spoofed = summary("spoofed", mean=0.8, last=0.9)
    features = PreProcess().spatial_features([spoofed, *normal])
    assert features["spoofed"]["spatial_delta_mean"] == pytest.approx(0.3)
    assert features["spoofed"]["spatial_delta_last"] == pytest.approx(0.4)
    assert features["spoofed"]["neighbor_count"] == 3


def test_lonely_sensor_gets_zeros():
    features = PreProcess().spatial_features([summary("alone")])
    assert features["alone"] == dict.fromkeys(CONFIG.spatial_keys, 0.0)


# --- process ------------------------------------------------------------------


def test_every_sensor_of_a_generated_window_gets_every_feature():
    telemetry, _ = generate(seed=1, sensors=8, duration=20)
    features = PreProcess().process(telemetry)
    assert set(features) == {message["sensor_id"] for message in telemetry}
    for sensor_features in features.values():
        assert tuple(sensor_features) == PreProcess().feature_keys(
            CONFIG.default_method
        )
        assert all(math.isfinite(value) for value in sensor_features.values())


@pytest.mark.parametrize("method", ["none", "fft", "haar"])
def test_method_selects_the_decoupling_keys(method):
    window = [make_message(second=s, value=10.0 + s) for s in range(8)]
    features = PreProcess(method).process(window)
    assert tuple(features["water_level-01"]) == PreProcess().feature_keys(method)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        PreProcess("magic")


def test_duplicates_are_counted_not_double_used():
    first = make_message(second=0, value=10.0)
    window = [first, make_message(second=1, value=20.0), dict(first)]
    features = PreProcess().process(window)["water_level-01"]
    assert features["duplicate_count"] == 1
    assert features["sample_count"] == 2


def test_message_without_metadata_still_gets_features():
    window = [
        make_message("bare", value=v, second=s, with_metadata=False)
        for s, v in enumerate([1.0, 2.0, 3.0, 4.0])
    ]
    features = PreProcess().process(window)["bare"]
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
    features = PreProcess().process(window)
    deltas = {sid: abs(f["spatial_delta_mean"]) for sid, f in features.items()}
    assert max(deltas, key=deltas.__getitem__) == "water_level-00"


def test_year_old_message_without_metadata_gives_finite_features_in_bounded_memory():
    window = [make_message(second=s, value=10.0 + s) for s in range(8)]
    old = make_message(value=99.0, with_metadata=False)
    old["timestamp"] = "2025-10-02T00:00:00Z"
    window.insert(4, old)
    tracemalloc.start()
    features = PreProcess().process(window)["water_level-01"]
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
    features = PreProcess().process(window)
    assert set(features) == {"water_level-01", "water_level-02"}
    for sensor_features in features.values():
        assert all(math.isfinite(value) for value in sensor_features.values())


def test_empty_window_gives_no_features():
    assert PreProcess().process([]) == {}


def test_non_finite_value_is_dropped():
    window = [make_message(second=s, value=10.0 + s) for s in range(6)]
    window.append(make_message(second=7, value=float("nan")))
    features = PreProcess().process(window)
    assert list(features) == ["water_level-01"]
    assert features["water_level-01"]["sample_count"] == 6
    assert all(math.isfinite(value) for value in features["water_level-01"].values())


def test_message_without_cluster_or_metadata_gets_every_feature():
    window = [
        {
            "sensor_id": "s1",
            "timestamp": f"2026-10-02T00:00:0{s}",
            "value": 1.0 + s,
        }
        for s in range(6)
    ]
    features = PreProcess().process(window)
    assert tuple(features["s1"]) == PreProcess().feature_keys("none")
    assert len(features["s1"]) == 15

import sys
from pathlib import Path

# research/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.evaluation.evaluate import rule_flags, sensor_windows  # noqa: E402


def reading(second, value, order):
    return {
        "sensor_id": "water_level-01",
        "cluster_id": "water_level",
        "value": value,
        "unit": "cm",
        "timestamp": f"2026-10-02T00:00:{second:02d}Z",
        "metadata": {
            "lat": None,
            "lon": None,
            "packet_order": order,
            "type": "water_level",
            "upper_range": 300.0,
            "lower_range": 0.0,
        },
    }


def test_a_replay_lands_in_the_window_it_arrives_in():
    lines = [reading(s, 100.0 + s, s + 1) for s in range(25)]
    lines.append(reading(3, 103.0, 4))  # old message, arriving after second 24
    labels = [{"label": "normal"}] * 25 + [{"label": "replayed"}]
    windows = sensor_windows(lines, labels)
    assert [len(window) for window, _ in windows] == [20, 6]
    assert windows[0][1] == {"water_level-01": {"normal"}}
    assert windows[1][1] == {"water_level-01": {"normal", "replayed"}}


def test_rules_flag_out_of_range_and_three_equal_values_in_a_row():
    def flagged(values):
        window = [reading(s, v, s + 1) for s, v in enumerate(values)]
        return rule_flags(window)["water_level-01"]

    assert not flagged([10.0, 11.0, 11.0, 12.0])  # two equal values: not stuck
    assert flagged([10.0, 11.0, 11.0, 11.0])
    assert flagged([10.0, 301.0, 12.0])  # above the 0-300 cm range

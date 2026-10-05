import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

# research/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research import intel_lab  # noqa: E402
from research.intel_lab import (  # noqa: E402
    ORIGIN_LAT,
    ORIGIN_LON,
    SAMPLE_SECONDS,
    TYPES,
    locations_from_lines,
    parse_line,
    readings_from_lines,
    real_fault,
    to_messages,
)

GOOD = "2004-02-28 01:03:16.33393 11 1 19.3024 38.4629 45.08 2.68742"
GOOD_AT_SLOT_2 = "2004-02-28 01:01:02.0 11 1 19.3024 38.4629 45.08 2.68742"
BATTERY_FAULT = "2004-03-31 03:38:15.757551 2 1 122.153 -3.91901 11.04 2.03397"
LOW_VOLTAGE = "2004-03-01 10:00:00.0 12 1 21.0 40.0 50.0 2.30"


def line(time, mote=1, epoch=7):
    return f"2004-02-28 {time} {epoch} {mote} 20.0 40.0 50.0 2.6"


def test_good_line_is_parsed():
    seconds = datetime(2004, 2, 28, 1, 3, 16, 333930, tzinfo=UTC).timestamp()
    assert parse_line(GOOD) == (seconds, 11, 1, 19.3024, 38.4629, 45.08, 2.68742)


@pytest.mark.parametrize(
    "line",
    [
        "2004-02-28 01:03:16.33393 11 1 19.3024 38.4629 45.08",  # missing field
        "2004-02-28 01:03:16.33393 11 1 19.3 abc 45.08 2.68",  # not a number
        "2004-02-28 01:03:16.33393 11 58 19.3 38.4 45.08 2.68",  # not a real mote
        "2004-02-28 01:03:16.33393 65535 1 19.3 38.4 45.08 2.68",  # counter artefact
        "2004-02-30 01:03:16.33393 11 1 19.3 38.4 45.08 2.68",  # bad date
        "2004-02-28 25:03:16.33393 11 1 19.3 38.4 45.08 2.68",  # bad time
    ],
)
def test_unusable_lines_are_skipped(line):
    assert parse_line(line) is None


def test_slots_count_sampling_periods_since_the_first_reading():
    assert SAMPLE_SECONDS == 31.0
    readings = readings_from_lines(
        [
            line("01:01:02.0", mote=1, epoch=900),  # +62 s
            line("01:00:31.2", mote=1, epoch=3),  # +31.2 s
            line("01:00:00.0", mote=1, epoch=500),  # first reading
        ]
    )
    assert readings.slot.tolist() == [0, 1, 2]


def test_slot_ignores_the_per_mote_epoch_counter():
    # same epoch number, a week apart (a mote restarted its counter)
    readings = readings_from_lines(
        [
            "2004-02-28 01:00:00.0 5 1 20.0 40.0 50.0 2.6",
            "2004-03-06 01:00:00.0 5 1 20.0 40.0 50.0 2.6",
        ]
    )
    assert readings.slot.tolist() == [0, round(7 * 86400 / SAMPLE_SECONDS)]


def test_readings_are_sorted_by_slot_then_mote():
    lines = [
        line("01:00:31.0", mote=7),
        line("01:00:00.0", mote=9),
        line("01:00:31.0", mote=3),
    ]
    readings = readings_from_lines(lines)
    assert readings.slot.tolist() == [0, 1, 1]
    assert readings.mote.tolist() == [9, 3, 7]
    assert readings.values["temperature"].tolist() == [20.0, 20.0, 20.0]


def test_low_voltage_or_impossible_values_are_real_faults():
    readings = readings_from_lines([GOOD, BATTERY_FAULT, LOW_VOLTAGE])
    # sorted by time: GOOD (Feb 28), LOW_VOLTAGE (Mar 1), BATTERY_FAULT (Mar 31)
    assert real_fault(readings).tolist() == [False, True, True]


def test_locations_become_lat_lon_offsets():
    locations = locations_from_lines(["1 0 0", "2 111.32 0", "3 0 111.32", "bad line"])
    assert locations[1] == (ORIGIN_LAT, ORIGIN_LON)
    assert locations[2][0] == ORIGIN_LAT
    lon_offset = 0.001 / np.cos(np.radians(ORIGIN_LAT))
    assert locations[2][1] == pytest.approx(ORIGIN_LON + lon_offset)
    assert locations[3] == (pytest.approx(ORIGIN_LAT + 0.001), ORIGIN_LON)
    assert 4 not in locations


def test_each_reading_becomes_three_schema_messages_without_voltage():
    # slot 2 = 62 s after the first reading
    readings = readings_from_lines([line("01:00:00.0", mote=2), GOOD_AT_SLOT_2])
    messages = to_messages(readings, np.array([1]), {1: (36.8, 10.2)})
    assert [m["sensor_id"] for m in messages] == [
        "temperature-01",
        "humidity-01",
        "light-01",
    ]
    temperature = messages[0]
    assert temperature["cluster_id"] == "temperature"
    assert temperature["value"] == 19.3024
    assert temperature["timestamp"] == "2004-02-28T00:00:02Z"  # slot 2 -> +2 s
    assert temperature["metadata"] == {
        "lat": 36.8,
        "lon": 10.2,
        "packet_order": 11,  # the mote's own epoch counter, not the slot
        "type": "temperature",
        "upper_range": TYPES["temperature"][2],
        "lower_range": TYPES["temperature"][1],
    }
    assert all("voltage" not in str(message) for message in messages)


def test_jittered_readings_in_one_slot_keep_distinct_packet_orders():
    # one mote, 20 s apart: same slot after rounding, but two different epochs
    readings = readings_from_lines(
        [line("01:00:00.0", epoch=40), line("01:00:20.0", epoch=41)]
    )
    assert readings.slot.tolist() == [0, 1]  # 20 s / 31 s rounds to slot 1
    close = readings_from_lines(
        [line("01:00:00.0", epoch=40), line("01:00:12.0", epoch=41)]
    )
    assert close.slot.tolist() == [0, 0]
    messages = to_messages(close, np.array([0, 1]), {})
    temperatures = [m for m in messages if m["metadata"]["type"] == "temperature"]
    assert len({m["timestamp"] for m in temperatures}) == 1
    assert [m["metadata"]["packet_order"] for m in temperatures] == [40, 41]


def test_no_usable_lines_give_empty_readings():
    readings = readings_from_lines([])
    assert len(readings) == 0
    assert readings.values["light"].tolist() == []


def test_values_can_be_overridden_and_missing_locations_are_null():
    readings = readings_from_lines([GOOD])
    faulty = {name: column + 1.0 for name, column in readings.values.items()}
    messages = to_messages(readings, np.array([0]), {}, faulty)
    assert messages[0]["value"] == pytest.approx(20.3024)
    assert messages[0]["metadata"]["lat"] is None


@pytest.mark.parametrize(
    ("temperature", "humidity", "light", "fault"),
    [
        (50.0, 40.0, 10.0, False),  # boundary is still valid
        (50.5, 40.0, 10.0, True),
        (-0.5, 40.0, 10.0, True),
        (20.0, 100.5, 10.0, True),
        (20.0, -0.5, 10.0, True),
        (20.0, 40.0, -1.0, True),
    ],
)
def test_impossible_values_are_faults_even_with_a_good_battery(
    temperature, humidity, light, fault
):
    line = f"2004-03-01 10:00:00.0 12 1 {temperature} {humidity} {light} 2.6"
    assert real_fault(readings_from_lines([line])).tolist() == [fault]


def test_failed_download_leaves_no_cache_file(tmp_path, monkeypatch):
    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, size=-1):
            raise ConnectionError("dropped")

    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(intel_lab.urllib.request, "urlopen", lambda *a, **k: Broken())
    with pytest.raises(ConnectionError):
        intel_lab.download("data.txt.gz")
    assert list(tmp_path.iterdir()) == []

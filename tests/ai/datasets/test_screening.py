import dataclasses
import logging
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from guardian_layer.ai.datasets.windows import LabelledWindows
from guardian_layer.utils.dataset_config import (
    DatasetSettings,
    InjectionSettings,
    ScreeningSettings,
)
from guardian_layer.utils.schema import Anomalies, LabeledReading, Metadata, Sensor

pytest.importorskip("ioos_qc")  # the research group

from guardian_layer.ai.datasets.screening import (  # noqa: E402
    FAIL,
    SUSPECT,
    CleanScreen,
    limits_of,
)

START = datetime(2026, 1, 1, tzinfo=UTC)
READINGS = 400  # 20 windows of 20 readings, one sensor
LIMITS = {
    "labelled_sources": ("labelled",),
    "gross_range": {"temperature": (-50.0, 60.0)},
    "spike": {".*": (5.0, 10.0)},
    "rate_of_change": {".*": (10.0, 20.0)},
    # 10 and 30 readings of a source read every second
    "flat_line": {".*": (10 / 3600, 30 / 3600)},
}


@pytest.fixture
def screening_log(caplog):
    # the guardian_layer logger does not propagate: caplog's root handler sees nothing
    name = "guardian_layer.ai.datasets.screening"
    module_logger = logging.getLogger(name)
    module_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=name)
    yield caplog
    module_logger.removeHandler(caplog.handler)


def series(values, source="src", labels=None, events=()):
    """One temperature sensor with these values, a second apart, read and grouped;
    ``labels`` and ``events``: the readings that carry one."""
    readings = [
        LabeledReading(
            sensor=Sensor(
                sensor_id=f"{source}:1:temperature",
                cluster_id=f"{source}:temperature",
                value=float(value),
                unit="C",
                timestamp=START + timedelta(seconds=index),
                metadata=Metadata(
                    lat=None, lon=None, packet_order=index, type="temperature"
                ),
            ),
            label=(labels or {}).get(index),
            event=index in events,
        )
        for index, value in enumerate(values)
    ]
    injection = InjectionSettings(sample_seconds={source: 1.0})
    builder = LabelledWindows(DatasetSettings(injection=injection))
    data = builder.read(source, readings)
    return data, builder.window_groups(data, builder.min_samples)


def normal(readings=READINGS):
    return 20.0 + np.random.default_rng(0).normal(size=readings)


def flags(values, **limits):
    data, groups = series(values)
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS | limits))
    return screen.window_flags(data, groups, np.ones(1))


def failing(flagged):
    return {test: np.flatnonzero(f == FAIL).tolist() for test, f in flagged.items()}


NOTHING = {"gross_range": [], "spike": [], "rate_of_change": [], "flat_line": []}


def test_normal_readings_pass_every_test():
    assert failing(flags(normal())) == NOTHING


def test_a_value_no_such_sensor_can_give_fails_the_range():
    values = normal()
    values[100:120] = 200.0 + normal(20)
    assert failing(flags(values))["gross_range"] == [5]


def test_a_one_reading_jump_there_and_back_fails_the_spike():
    values = normal()
    values[105] += 15.0
    assert failing(flags(values)) == NOTHING | {"spike": [5]}


def test_a_smaller_jump_is_only_suspect():
    values = normal()
    values[105] += 9.0
    flagged = flags(values)["spike"]
    assert np.flatnonzero(flagged == SUSPECT).tolist() == [5]
    assert FAIL not in flagged


def test_a_jump_that_stays_fails_the_rate_of_change_only():
    values = normal()
    values[105:] += 30.0
    assert failing(flags(values)) == NOTHING | {"rate_of_change": [5]}


def test_the_jumps_are_sized_in_the_sensors_own_spread():
    values = normal()
    values[105] += 15.0
    data, groups = series(values)
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS))
    flagged = screen.window_flags(data, groups, np.array([3.0]))
    assert failing(flagged) == NOTHING


def test_a_sensor_without_a_spread_is_only_range_and_flat_tested():
    values = normal()
    values[105] += 15.0
    data, groups = series(values)
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS))
    assert failing(screen.window_flags(data, groups, np.zeros(1))) == NOTHING


def test_a_frozen_stretch_fails_back_to_its_start():
    values = normal()
    values[95:145] = values[95]  # windows 4 to 7
    assert failing(flags(values)) == NOTHING | {"flat_line": [4, 5, 6, 7]}


def test_a_short_flat_stretch_is_only_suspect():
    values = normal()
    values[100:118] = values[100]
    flagged = flags(values)["flat_line"]
    assert np.flatnonzero(flagged == SUSPECT).tolist() == [5]
    assert FAIL not in flagged


def test_a_type_that_may_stay_flat_is_not_flat_tested():
    values = normal()
    values[95:145] = 0.0
    flagged = flags(
        values,
        flat_line={"temperature": None, ".*": (10 / 3600, 30 / 3600)},
        rate_of_change={},
    )
    assert failing(flagged) == NOTHING


def test_the_first_matching_pattern_of_source_and_type_rules():
    values = normal()
    values[100:120] += 45.0  # 65 degrees
    outdoor = {"other/temp": (-5.0, 5.0), "src/temp": (-50.0, 90.0), "temp": (0.0, 1.0)}
    flagged = flags(values, gross_range=outdoor, rate_of_change={})
    assert failing(flagged) == NOTHING


def test_a_gas_sensor_may_stay_at_its_lowest_value():
    limits = ScreeningSettings().flat_line
    name = "array_of_things/chemsense_o3_concentration"
    assert limits_of(limits, name) is None


def test_a_jump_across_missing_readings_is_not_one():
    values = normal()
    values[100:] += 30.0
    data, groups = series(values)
    gap = data.readings.slot + 50 * (data.readings.slot >= 100)
    data = dataclasses.replace(
        data, readings=dataclasses.replace(data.readings, slot=gap)
    )
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS))
    assert failing(screen.window_flags(data, groups, np.ones(1))) == NOTHING


def test_a_flat_stretch_does_not_cross_missing_readings():
    values = normal()
    values[90:130] = values[90]
    data, groups = series(values)
    gap = data.readings.slot + 50 * (data.readings.slot >= 110)
    data = dataclasses.replace(
        data, readings=dataclasses.replace(data.readings, slot=gap)
    )
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS))
    assert FAIL not in screen.window_flags(data, groups, np.ones(1))["flat_line"]


def test_sensors_read_faster_than_a_second_are_tested_too():
    values = normal()
    values[95:145] = values[95]
    data, groups = series(values)
    info = dataclasses.replace(data.info, sample_seconds=np.array(0.1))
    data = dataclasses.replace(data, info=info)
    tenth = {".*": (1 / 3600, 3 / 3600)}  # the same 10 and 30 readings
    screen = CleanScreen(
        ScreeningSettings.model_validate(LIMITS | {"flat_line": tenth})
    )
    flagged = screen.window_flags(data, groups, np.ones(1))
    assert failing(flagged) == NOTHING | {"flat_line": [4, 5, 6, 7]}


def test_only_windows_that_fail_are_dirty_and_the_counts_are_logged(screening_log):
    values = normal()
    values[105] += 15.0
    values[205] += 9.0  # suspect
    data, groups = series(values)
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS))
    dirty = screen(data, groups, np.ones(1))
    assert np.flatnonzero(dirty).tolist() == [5]
    record = next(
        r for r in screening_log.records if r.getMessage() == "Screened clean windows"
    )
    assert record.source == "src"
    assert record.failed == {"temperature": {"spike": 1}}


def test_a_source_with_its_own_fault_labels_is_not_screened():
    values = normal()
    values[105] += 15.0
    data, groups = series(values, source="labelled")
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS))
    assert not screen(data, groups, np.ones(1)).any()


def test_real_faults_and_events_are_never_screened():
    values = normal()
    values[[105, 205]] += 15.0
    labels = {103: Anomalies.SENSOR_MALFUNCTION}
    data, groups = series(values, labels=labels, events={206})
    screen = CleanScreen(ScreeningSettings.model_validate(LIMITS))
    assert not screen(data, groups, np.ones(1)).any()

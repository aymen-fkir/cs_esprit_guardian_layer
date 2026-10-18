import logging
from datetime import UTC, datetime

import pytest

from guardian_layer.ai.datasets.chicago_beach import ChicagoBeach
from guardian_layer.utils.config import DatasetSettings

WATER = (
    "Beach Name,Measurement Timestamp,Water Temperature,Turbidity,Transducer Depth,"
    "Wave Height,Wave Period,Battery Life,Measurement Timestamp Label,Measurement ID\n"
    "Calumet Beach,06/14/2019 07:00:00 PM,16.0,2.18,,0.1,3.0,11.8,x,a\n"
    "Calumet Beach,06/14/2019 06:00:00 PM,15.5,2.10,,0.2,3.0,11.8,x,b\n"
)
WEATHER = (
    "Station Name,Measurement Timestamp,Air Temperature,Wet Bulb Temperature,Humidity,"
    "Rain Intensity,Interval Rain,Total Rain,Precipitation Type,Wind Direction,"
    "Wind Speed,Maximum Wind Speed,Barometric Pressure,Solar Radiation,Heading,"
    "Battery Life,Measurement Timestamp Label,Measurement ID\n"
    "63rd Street Weather Station,09/27/2018 10:00:00 AM,16.40,12.2,61,0.0,0.00,260.3,0,"
    "231,2.5,4.7,996.3,484,356,11.9,x,c\n"
)


@pytest.fixture
def beach_log(caplog):
    # the guardian_layer logger does not propagate: caplog's root handler sees nothing
    module_logger = logging.getLogger("guardian_layer.ai.datasets.chicago_beach")
    module_logger.addHandler(caplog.handler)
    caplog.set_level(logging.DEBUG, logger="guardian_layer.ai.datasets.chicago_beach")
    yield caplog
    module_logger.removeHandler(caplog.handler)


def load(tmp_path):
    folder = tmp_path / "chicago_beach"
    folder.mkdir()
    (folder / "water_sensors.csv").write_bytes(WATER.encode())
    (folder / "weather_stations.csv").write_bytes(WEATHER.encode())
    return list(ChicagoBeach(DatasetSettings(root=str(tmp_path))).load())


def by_type(readings, kind):
    return [r for r in readings if r.sensor.metadata and r.sensor.metadata.type == kind]


def test_pm_time_is_parsed(tmp_path):
    water = by_type(load(tmp_path), "water_temperature")
    assert water[-1].sensor.timestamp == datetime(2019, 6, 14, 19, tzinfo=UTC)
    assert water[0].sensor.sensor_id == "chicago_beach:Calumet Beach:water_temperature"
    assert water[0].sensor.unit == "°C"


def test_unsorted_rows_come_out_in_time_order(tmp_path):
    water = by_type(load(tmp_path), "water_temperature")
    assert [r.sensor.value for r in water] == [15.5, 16.0]


def test_skipped_columns_are_absent(tmp_path):
    kinds = {r.sensor.metadata.type for r in load(tmp_path) if r.sensor.metadata}
    assert "air_temperature" in kinds
    assert not kinds & {"total_rain", "battery_life", "heading", "precipitation_type"}


def test_empty_cell_is_skipped(tmp_path, beach_log):
    assert not by_type(load(tmp_path), "transducer_depth")
    warnings = [r for r in beach_log.records if r.levelno == logging.WARNING]
    assert {r.skipped for r in warnings} == {2}  # both empty transducer depths

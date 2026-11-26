"""Fixtures the Parquet tests share (#158): test files are not a package, so they
cannot import each other's helpers."""

import dataclasses
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from guardian_layer.utils.dataset_config import DatasetSettings, ParquetSettings
from guardian_layer.utils.schema import Anomalies, LabeledReading, Metadata, Sensor

START = datetime(2004, 1, 1, tzinfo=UTC)


def fake_stream(
    stations: tuple[str, ...] = ("1", "2", "10"),
    types: tuple[str, ...] = ("temperature", "humidity"),
    slots: int = 60,
    period: float = 31.0,
    seed: int = 0,
) -> list[LabeledReading]:
    """Readings of source ``src`` as to_readings yields them, with a range on
    humidity, a location on station 1 only, and a few labels and events."""
    rng = np.random.default_rng(seed)
    orders: defaultdict[str, int] = defaultdict(int)
    readings = []
    for slot in range(slots):
        for s, station in enumerate(stations):
            for k, kind in enumerate(types):
                sensor_id = f"src:{station}:{kind}"
                orders[sensor_id] += 1
                ranged = kind == "humidity"
                sensor = Sensor(
                    sensor_id=sensor_id,
                    cluster_id=f"src:{kind}",
                    value=float(10 * k + s + rng.normal(0.0, 1.0)),
                    unit="u",
                    timestamp=START
                    + timedelta(seconds=slot * period + rng.uniform(0, 3.0)),
                    metadata=Metadata(
                        lat=40.0 if s == 0 else None,
                        lon=-3.0 if s == 0 else None,
                        packet_order=orders[sensor_id],
                        type=kind,
                        lower_range=0.0 if ranged else None,
                        upper_range=100.0 if ranged else None,
                    ),
                )
                label = Anomalies.OUT_OF_RANGE if slot % 17 == 3 else None
                readings.append(
                    LabeledReading(sensor=sensor, label=label, event=slot % 23 == 5)
                )
    return readings


def assert_same(a: object, b: object) -> None:
    """Two dataclasses of arrays are equal field by field (NaN equals NaN)."""
    for field in dataclasses.fields(a):  # pyright: ignore[reportArgumentType]
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, np.ndarray):
            assert x.dtype.kind == np.asarray(y).dtype.kind, field.name
            np.testing.assert_array_equal(x, y, err_msg=field.name)
        elif dataclasses.is_dataclass(x):
            assert_same(x, y)
        else:
            assert x == y, field.name


def set_root(settings: DatasetSettings, folder: Path) -> DatasetSettings:
    """The settings, reading the Parquet copy in ``folder``."""
    parquet = ParquetSettings(**{**settings.parquet.model_dump(), "root": str(folder)})
    return settings.model_copy(update={"parquet": parquet})


@pytest.fixture
def make_readings() -> Callable[..., list[LabeledReading]]:
    return fake_stream


@pytest.fixture
def same() -> Callable[[object, object], None]:
    return assert_same


@pytest.fixture
def with_root() -> Callable[[DatasetSettings, Path], DatasetSettings]:
    return set_root

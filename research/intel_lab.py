"""Intel Berkeley Research Lab sensor data in the agreed telemetry schema.

54 Mica2Dot motes, Feb 28 - Apr 5 2004, one reading every ~31 s.
Source: https://db.csail.mit.edu/labdata/labdata.html — free to use; the authors ask to
be acknowledged in published work.

Time comes from each reading's real date + time, cut into sampling slots: slot n is the
n-th ~31 s period since the first reading, shared by all motes. It is rescaled to
START + n seconds, so a 20 s window holds ~20 consecutive slots. The per-mote epoch
counter restarts, so it is not a clock; it stays the packet sequence number
(packet_order). Voltage is never emitted as a sensor: it is
only used to find real (battery) faults.
"""

import gzip
import math
import os
import shutil
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

BASE_URL = "https://db.csail.mit.edu/labdata/"
DATA_FILE = "data.txt.gz"
LOCATIONS_FILE = "mote_locs.txt"
# type -> (unit, lower_range, upper_range); light saturates at 1847.36 lux
TYPES: dict[str, tuple[str, float, float]] = {
    "temperature": ("C", 0.0, 50.0),
    "humidity": ("%", 0.0, 100.0),
    "light": ("lux", 0.0, 1847.36),
}
VOLTAGE_MIN = 2.4  # below this, readings go bad (only 4 impossible readings above it)
MOTES = range(1, 55)  # ids 55-58 in the file are not real motes
BAD_EPOCH = 65535  # 16-bit counter artefact
SAMPLE_SECONDS = 31.0  # motes report about every 31 s
START = datetime(2004, 2, 28, tzinfo=UTC)
ORIGIN_LAT, ORIGIN_LON = 36.79, 10.18  # mote x/y metres become offsets from here
METRES_PER_DEGREE = 111_320.0

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Readings:
    """All readings as columns, sorted by (slot, mote)."""

    slot: IntArray  # time: n-th ~31 s sampling period since the first reading
    epoch: IntArray  # the mote's own packet sequence counter (packet_order)
    mote: IntArray
    values: dict[str, FloatArray]  # one array per type in TYPES
    voltage: FloatArray

    def __len__(self) -> int:
        return len(self.slot)


def parse_line(line: str) -> tuple[float, int, int, float, float, float, float] | None:
    """(seconds, epoch, mote, temperature, humidity, light, voltage), or None.

    ``seconds`` is the reading's date + time (naive lab time, read as UTC: only
    differences matter).
    """
    parts = line.split()
    if len(parts) != 8:
        return None
    try:
        seconds = datetime.fromisoformat(f"{parts[0]} {parts[1]}").replace(tzinfo=UTC)
        epoch, mote = int(parts[2]), int(parts[3])
        temperature, humidity, light, voltage = (float(p) for p in parts[4:])
    except ValueError:
        return None
    if mote not in MOTES or epoch == BAD_EPOCH:
        return None
    return seconds.timestamp(), epoch, mote, temperature, humidity, light, voltage


def readings_from_lines(lines: Iterable[str]) -> Readings:
    rows = [row for line in lines if (row := parse_line(line)) is not None]
    columns = np.array(rows, dtype=np.float64).reshape(-1, 7).T
    seconds = columns[0]
    start = seconds.min() if len(seconds) else 0.0
    slot = np.round((seconds - start) / SAMPLE_SECONDS).astype(np.int64)
    mote = columns[2].astype(np.int64)
    order = np.lexsort((mote, slot))  # by slot, then mote
    return Readings(
        slot=slot[order],
        epoch=columns[1].astype(np.int64)[order],
        mote=mote[order],
        values={name: columns[3 + i][order] for i, name in enumerate(TYPES)},
        voltage=columns[6][order],
    )


def locations_from_lines(lines: Iterable[str]) -> dict[int, tuple[float, float]]:
    """mote -> (lat, lon) from 'mote x y' lines (metres in the lab)."""
    metres_per_lon = METRES_PER_DEGREE * math.cos(math.radians(ORIGIN_LAT))
    locations = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 3:
            x, y = float(parts[1]), float(parts[2])
            locations[int(parts[0])] = (
                ORIGIN_LAT + y / METRES_PER_DEGREE,
                ORIGIN_LON + x / metres_per_lon,
            )
    return locations


def data_dir() -> Path:
    default = Path.home() / ".cache" / "guardian_layer" / "intel_lab"
    return Path(os.environ.get("GUARDIAN_DATA_DIR", default))


def download(name: str) -> Path:
    """Fetch a dataset file once into the cache directory (outside the repo).

    Writes to a ``.part`` file first, so an interrupted download is never cached.
    """
    path = data_dir() / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
            with partial.open("wb") as file:
                shutil.copyfileobj(response, file)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def load() -> tuple[Readings, dict[int, tuple[float, float]]]:
    with gzip.open(download(DATA_FILE), "rt") as file:
        readings = readings_from_lines(file)
    with download(LOCATIONS_FILE).open() as file:
        locations = locations_from_lines(file)
    return readings, locations


def real_fault(readings: Readings) -> BoolArray:
    """Battery faults: low voltage or a physically impossible value."""
    temperature = readings.values["temperature"]
    humidity = readings.values["humidity"]
    return (
        (readings.voltage < VOLTAGE_MIN)
        | (temperature < 0)
        | (temperature > 50)
        | (humidity < 0)
        | (humidity > 100)
        | (readings.values["light"] < 0)
    )


def timestamp(slot: int) -> str:
    """Rescaled time: slot n -> START + n seconds."""
    return (START + timedelta(seconds=slot)).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_messages(
    readings: Readings,
    rows: IntArray,
    locations: dict[int, tuple[float, float]],
    values: dict[str, FloatArray] | None = None,
) -> list[dict[str, Any]]:
    """Agreed-schema messages (3 per reading, no voltage) for the given rows.

    ``values`` overrides readings.values, e.g. with injected faults.
    """
    values = readings.values if values is None else values
    messages = []
    for row in rows:
        mote, slot = int(readings.mote[row]), int(readings.slot[row])
        epoch = int(readings.epoch[row])
        lat, lon = locations.get(mote, (None, None))
        for name, (unit, low, high) in TYPES.items():
            messages.append(
                {
                    "sensor_id": f"{name}-{mote:02d}",
                    "cluster_id": name,
                    "value": float(values[name][row]),
                    "unit": unit,
                    "timestamp": timestamp(slot),
                    "metadata": {
                        "lat": lat,
                        "lon": lon,
                        "packet_order": epoch,
                        "type": name,
                        "upper_range": high,
                        "lower_range": low,
                    },
                }
            )
    return messages

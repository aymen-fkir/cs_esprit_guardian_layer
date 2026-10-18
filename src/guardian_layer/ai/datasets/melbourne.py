"""City of Melbourne: microclimate sensors and hourly pedestrian counters.

Both files start with a BOM, use semicolons and are unsorted: sorted in memory.
"""

import csv
from collections.abc import Iterator

from guardian_layer.ai.datasets.common import (
    dataset_path,
    open_text,
    parse_float,
    to_readings,
    to_utc,
)
from guardian_layer.utils.config import DatasetSettings, get_settings
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import DatasetRow, LabeledReading

logger = get_logger(__name__)


class Melbourne:
    def __init__(self, settings: DatasetSettings | None = None) -> None:
        self.settings = settings or get_settings().datasets

    def place(self, text: str) -> tuple[float | None, float | None]:
        """``"-37.81, 144.96"`` -> (lat, lon); (None, None) when it is not a pair."""
        parts = text.split(",")
        if len(parts) != 2:
            return None, None
        lat, lon = parse_float(parts[0]), parse_float(parts[1])
        return (lat, lon) if lat is not None and lon is not None else (None, None)

    def microclimate_rows(self) -> Iterator[DatasetRow]:
        config = self.settings.melbourne
        path = dataset_path(self.settings, config.folder, config.microclimate_file)
        skipped = 0
        with open_text(path) as file:
            for row in csv.DictReader(file, delimiter=";"):
                station = row.get("device_id") or ""
                try:
                    timestamp = to_utc(row.get("received_at") or "")
                except ValueError:
                    timestamp = None
                lat, lon = self.place(row.get("latlong") or "")
                for column, kind in config.microclimate_columns.items():
                    value = parse_float(row.get(column) or "")
                    if not station or timestamp is None or value is None:
                        skipped += 1
                        continue
                    yield DatasetRow(
                        timestamp,
                        station,
                        kind,
                        config.microclimate_unit,
                        value,
                        lat,
                        lon,
                    )
        if skipped:
            logger.warning("Skipped Melbourne values", path=str(path), skipped=skipped)

    def pedestrian_rows(self) -> Iterator[DatasetRow]:
        config = self.settings.melbourne
        path = dataset_path(self.settings, config.folder, config.pedestrian_file)
        skipped = 0
        with open_text(path) as file:
            for row in csv.DictReader(file, delimiter=";"):
                station = row.get("sensor_name") or ""
                value = parse_float(row.get("pedestriancount") or "")
                try:  # the count of the hour that starts at hourday
                    hour = int(row.get("hourday") or "")
                    timestamp = to_utc(f"{row.get('sensing_date')} {hour:02d}:00")
                except ValueError:
                    timestamp = None
                if not station or timestamp is None or value is None:
                    skipped += 1
                    continue
                lat, lon = self.place(row.get("location") or "")
                yield DatasetRow(
                    timestamp,
                    station,
                    config.pedestrian_kind,
                    config.pedestrian_unit,
                    value,
                    lat,
                    lon,
                )
        if skipped:
            logger.warning("Skipped Melbourne values", path=str(path), skipped=skipped)

    def rows(self) -> Iterator[DatasetRow]:
        yield from self.microclimate_rows()
        yield from self.pedestrian_rows()

    def load(self) -> Iterator[LabeledReading]:
        """Microclimate and pedestrian series, each sensor oldest-first."""
        return to_readings("melbourne", self.rows(), sort=True)

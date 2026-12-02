from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import AwareDatetime, BaseModel, Field


class Anomalies(StrEnum):
    OUT_OF_RANGE = "out_of_range"
    SPOOFED_DATA = "spoofed_data"
    NOT_SENSOR_DATA = "not_sensor_data"
    SENSOR_MALFUNCTION = "sensor_malfunction"
    SENSOR_IS_DOWN = "sensor_is_down"


class AnomalyRecord(BaseModel):
    """A message on telemetry-anomaly, with the fields action_taker reads."""

    device_id: str
    reading_id: str | None = None
    label: Anomalies | None  # None: the sensor is back to normal
    detected_at: AwareDatetime


class SensorType(StrEnum):
    WATER_LEVEL = "water_level"
    POWER_LOAD = "power_load"
    AIR_QUALITY = "air_quality"


@dataclass(frozen=True, slots=True)
class SensorRule:
    unit: str
    lower: float
    upper: float


class Metadata(BaseModel):
    lat: float | None = None
    lon: float | None = None
    packet_order: int
    type: str
    upper_range: float | None = None
    lower_range: float | None = None
    zone_id: str | None = None


SENSOR_RULES: dict[SensorType, SensorRule | None] = {
    SensorType.WATER_LEVEL: SensorRule("m", 0.0, 12.000),
    SensorType.POWER_LOAD: None,
    SensorType.AIR_QUALITY: None,
}


@dataclass(frozen=True, slots=True)
class VerificationResult:
    errors: tuple[str, ...] = ()
    anomalies: tuple[Anomalies, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def flagged(self) -> bool:
        return bool(self.anomalies)


class Sensor(BaseModel):
    sensor_id: str
    cluster_id: str
    value: float
    unit: str
    timestamp: datetime
    reading_id: str | None = None
    status: str | None = None
    metadata: Metadata | None = None
    quality_flags: list[Anomalies] = Field(default_factory=list)

    def model_post_init(self, context: Any) -> None:
        # trusted (research builds only): rebuilt from readings SensorValidator passed
        # when the read cache was built, so none of its checks run and no
        # OUT_OF_RANGE flag is added; the builder checks per chunk only that the
        # faulted values are finite and no rebuilt timestamp is in the future
        # `is not None` first: the live path pays no ABC isinstance check
        if (
            context is not None
            and isinstance(context, Mapping)
            and context.get("trusted") is True
        ):
            return
        from guardian_layer.utils.sensor_verification import SensorValidator

        result = SensorValidator(self).execute()
        if not result.valid:
            raise ValueError("; ".join(result.errors))
        self.quality_flags = list(
            dict.fromkeys((*self.quality_flags, *result.anomalies))
        )

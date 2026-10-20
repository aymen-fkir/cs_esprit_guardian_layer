from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from guardian_layer.data_transformer.factory_transformer import TransformerFactory
from guardian_layer.data_transformer.interface.factory_transformer_interface import (
    TransformerInterface,
)
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import Metadata, Sensor, TwinSensorReading, TwinStatus

logger = get_logger(__name__)


@TransformerFactory.register("twin_v1")
class TwinToGuardian(TransformerInterface):
    def transform(self, payload: Mapping[str, Any]) -> Sensor | None:

        status = payload.get("status")
        if status != TwinStatus.OK:
            if status in TwinStatus.__members__.values():
                logger.info(
                    "twin reading dropped: device=%s status=%s",
                    payload.get("device_id"),
                    status,
                )
            else:
                logger.warning(
                    "twin reading dropped: device=%s unknown status=%r",
                    payload.get("device_id"),
                    status,
                )
            return None

        try:
            reading = TwinSensorReading.model_validate(payload)
            location = reading.location if isinstance(reading.location, dict) else {}
            sensor = Sensor(
                sensor_id=reading.device_id,
                cluster_id=reading.device_type,
                value=reading.value,
                unit=reading.unit,
                timestamp=reading.ts,
                metadata=Metadata(
                    lat=location.get("lat"),
                    lon=location.get("lon"),
                    packet_order=reading.seq,
                    type=reading.device_type,
                ),
            )
        except ValidationError as error:
            logger.error(
                "twin reading rejected: device=%s %d invalid field(s): %s",
                payload.get("device_id"),
                error.error_count(),
                error.errors(include_url=False),
            )
            return None

        logger.info(
            "twin reading transformed: device=%s seq=%d",
            sensor.sensor_id,
            reading.seq,
        )
        return sensor

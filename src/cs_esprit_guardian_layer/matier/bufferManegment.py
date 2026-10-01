from .buffer import SensorBuffer
from .sensor import Sensor
class BufferManager:

    def __init__(self):

        # type -> sensorId -> buffer
        self.clusters: dict[
            str,
            dict[str, SensorBuffer]
        ] = {}

        
        self.buffers_by_sensor: dict[
            str,
            SensorBuffer
        ] = {}

    def add_sensor(
        self,
        sensor: Sensor
    ) -> SensorBuffer:

        sensor_type = "unknown"

        if (
            sensor.metadata
            and sensor.metadata.type
        ):
            sensor_type = sensor.metadata.type

        sensor_id = sensor.sensorId

        if sensor_id in self.buffers_by_sensor:

            buffer = self.buffers_by_sensor[
                sensor_id
            ]

        else:

            buffer = SensorBuffer(
                sensor_id=sensor_id,
                sensor_type=sensor_type
            )

            self.buffers_by_sensor[
                sensor_id
            ] = buffer

            if sensor_type not in self.clusters:
                self.clusters[sensor_type] = {}

            self.clusters[
                sensor_type
            ][sensor_id] = buffer

            

        buffer.add(sensor)

        

        return buffer
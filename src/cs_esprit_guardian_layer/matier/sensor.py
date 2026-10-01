
from pydantic import BaseModel






class Metadata(BaseModel):
    lon: float | None = None
    lat: float | None = None
    rank: int | None = None
    type: str | None = None
    upper_range: float | None = None
    lower_range: float | None = None


class Sensor(BaseModel):
    sensorId: str
    value: float
    unit: str
    timestamp: str
    metadata: Metadata | None = None
"""Settings for the AI pipeline, read only from config/settings.yaml.

The defaults below equal the shipped file, so tests need no file. Set
GUARDIAN_CONFIG to read another file (it must exist); environment variables
for the fields themselves are not read.
"""

import os
from functools import cache
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.schema import Anomalies

# the keys PreProcess actually writes; the YAML lists must equal these exactly (order
# too), or the model's feature columns would change silently
EXPECTED_KEYS: dict[str, Any] = {
    "method_keys": {
        "none": (),
        "fft": ("fft_low", "fft_mid", "fft_high", "fft_peak"),
        "haar": (
            "haar_d1_energy",
            "haar_d2_energy",
            "haar_d3_energy",
            "haar_d1_max_abs",
        ),
        "db4": ("db4_d1_energy", "db4_d2_energy", "db4_d3_energy", "db4_d1_max_abs"),
        "ssa": ("ssa_trend", "ssa_oscillation", "ssa_noise", "ssa_first_ratio"),
    },
    "counter_keys": (
        "duplicate_count",
        "out_of_order_count",
        "replay_count",
        "packet_gap_max",
    ),
    "value_keys": (
        "sample_count",
        "has_range",
        "mean",
        "variance",
        "rolling_variance_max",
        "rate_of_change_mean_abs",
        "rate_of_change_max_abs",
        "flatline_ratio",
    ),
    "spatial_keys": ("spatial_delta_mean", "spatial_delta_last", "neighbor_count"),
}


class PreprocessSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled key must not be ignored

    default_method: str = "none"

    # decoupling
    min_samples: int = 4  # fewer readings than this give all-zero decoupling features
    haar_levels: int = 3  # also used for db4
    method_keys: dict[str, tuple[str, ...]] = EXPECTED_KEYS["method_keys"].copy()

    # deduplication
    counter_keys: tuple[str, ...] = EXPECTED_KEYS["counter_keys"]
    # packet_order this far behind the highest seen is reordering; further is a replay
    out_of_order_tolerance: int = 2
    # packet_order this far from the sensor's median in the window is corrupt, not a
    # reference; 1 packet/s gives ~20 per 20 s window, so 1000 is generous
    max_jump: int = 1000

    # value features
    value_keys: tuple[str, ...] = EXPECTED_KEYS["value_keys"]
    rolling_samples: int = 5  # sub-window length for rolling variance
    # the window length: a replay without packet_order (or a bad clock) can carry a
    # timestamp years old, and a 1 s grid back to it would need gigabytes
    max_span_seconds: int = 20

    # spatial deltas
    spatial_keys: tuple[str, ...] = EXPECTED_KEYS["spatial_keys"]
    neighbors: int = Field(default=5, gt=0)  # k nearest, from the report's k-NN (k = 5)
    earth_radius_km: float = 6371.0
    # rows of the distance matrix per numpy call; 256 x 10,000 floats is ~20 MB per
    # array, ~100 MB peak with the temporaries of one block
    spatial_chunk_rows: int = Field(default=256, gt=0)

    @model_validator(mode="after")
    def check_methods(self) -> Self:
        for field, expected in EXPECTED_KEYS.items():
            if getattr(self, field) != expected:
                raise ValueError(f"{field} must equal the keys PreProcess writes")
        if self.default_method not in self.method_keys:
            raise ValueError(f"default_method {self.default_method!r} is unknown")
        return self


class StaticCheckSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # silence before the window end that counts as down (half the 20 s window)
    down_after_seconds: float = 10.0
    # distance from the neighbours' mean in range-scaled units (0.2 = 20 % of the range)
    spoof_delta: float = 0.2
    min_neighbors: int = 3  # fewer neighbours than this skip the spoof check
    # readings dated later than the window end plus this are ignored: one wrong or
    # spoofed clock must not make a silent sensor look alive (small skew is normal)
    future_tolerance_seconds: float = 2.0


class InferenceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_file: str = "model.json"  # XGBoost's own format: no pickle, safe to load
    meta_file: str = "meta.json"
    default_threshold: float = 0.5  # same as the research (research/general_model)
    # anomaly classes the model names, in order; class index 0 is always "normal"
    classes: tuple[Anomalies, ...] = (
        Anomalies.SENSOR_MALFUNCTION,
        Anomalies.NOT_SENSOR_DATA,
    )

    @model_validator(mode="after")
    def check_classes(self) -> Self:
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must list at least one label, each once")
        return self


class ElasticsearchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = ""
    username: str = "elastic"
    request_timeout_seconds: float = Field(default=5.0, gt=0)
    retry_attempts: int = Field(default=3, ge=0)
    retry_backoff_seconds: float = Field(default=0.5, ge=0)
    batch_size: int = Field(default=50, gt=0)
    batch_window_seconds: float = Field(default=0.05, ge=0)
    queue_size: int = Field(default=1000, gt=0)
    shutdown_timeout_seconds: float = Field(default=5.0, gt=0)
    error_log_interval_seconds: float = Field(default=30.0, ge=0)


class IntelLabSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "intel_lab"
    data_file: str = "data.txt.gz"
    locations_file: str = "mote_locs.txt"
    # type -> (unit, lower_range, upper_range), in the file's column order; light
    # saturates at 1847.36 lux
    types: dict[str, tuple[str, float, float]] = {
        "temperature": ("C", 0.0, 50.0),
        "humidity": ("%", 0.0, 100.0),
        "light": ("lux", 0.0, 1847.36),
    }
    voltage_min: float = 2.4  # below this, readings go bad
    first_mote: int = 1
    last_mote: int = 54  # ids 55-58 in the file are not real motes
    bad_epoch: int = 65535  # 16-bit counter artefact
    origin_lat: float = 36.79  # mote x/y metres become offsets from here
    origin_lon: float = 10.18
    metres_per_degree: float = 111_320.0
    skipped: dict[str, str] = {"voltage": "housekeeping; used only for the fault label"}


class NabSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "nab"
    windows_file: str = "labels__combined_windows.json"
    # local file = local_prefix + NAB name with "/" as "__"
    local_prefix: str = "data__"
    # NAB name -> (station, type, unit). NAB states no units: likely mph, %, s (MnDOT
    # detectors) and degrees F (values 57-86 indoors), but none is documented
    series: dict[str, tuple[str, str, str]] = {
        "realTraffic/speed_6005.csv": ("6005", "speed", "unknown"),
        "realTraffic/speed_7578.csv": ("7578", "speed", "unknown"),
        "realTraffic/speed_t4013.csv": ("t4013", "speed", "unknown"),
        "realTraffic/occupancy_6005.csv": ("6005", "occupancy", "unknown"),
        "realTraffic/occupancy_t4013.csv": ("t4013", "occupancy", "unknown"),
        "realTraffic/TravelTime_387.csv": ("387", "travel_time", "unknown"),
        "realTraffic/TravelTime_451.csv": ("451", "travel_time", "unknown"),
        "realKnownCause/ambient_temperature_system_failure.csv": (
            "office",
            "temperature",
            "unknown",
        ),
    }
    skipped: dict[str, str] = {
        "realKnownCause/machine_temperature_system_failure.csv": (
            "inside an industrial machine"
        ),
        "realKnownCause/nyc_taxi.csv": "passenger counts, not a sensor",
    }


class ArrayOfThingsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "array_of_things"
    data_file: str = "AoT_Chicago_2018-01-01_to_2019-12-31.csv.gz"
    time_format: str = "%Y/%m/%d %H:%M:%S"
    # shortcut: sensors.csv with the units is not in the local folder; read it once
    # it is added
    unit: str = "unknown"
    skipped_parameters: dict[str, str] = {"id": "a chip id, not a measurement"}
    skipped: dict[str, str] = {
        "value_raw": "uncalibrated; value_hrf is the calibrated value",
    }


class TrafficSpeedsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "traffic_speeds"
    chicago_file: str = "chicago_bus_regions.csv"
    nyc_file: str = "nyc_links.csv"
    unit: str = "unknown"  # neither dataset page states the speed unit
    skipped: dict[str, str] = {
        "bus_count": "metadata of the Chicago estimate",
        "num_reads": "metadata of the Chicago estimate",
        "travel_time": "derived from speed; 0 marks a NYC row with no measurement",
        "status": "not a measurement",
        "id": "row id",
    }


class UkTrafficSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "uk_traffic"
    pattern: str = "site_*.json"
    # column -> (type, unit); the units are in the column names
    columns: dict[str, tuple[str, str]] = {
        "Avg mph": ("average_speed", "mph"),
        "Total Volume": ("volume", "vehicles"),
    }
    skipped: dict[str, str] = {
        "length and speed bins": "a breakdown of Total Volume",
        "Time Interval": "row index within the day",
        "Site Name": "the file name is the station",
    }


class UkFloodSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "uk_flood"
    pattern: str = "readings-full-*.csv"
    skipped: dict[str, str] = {
        "date": "part of dateTime",
        "label": "station name text",
        "station": "station URL; the measure id names the station",
        "valueType": "part of the measure id",
        "period": "part of the measure id",
        "datumType": "part of the measure id",
        "location": "lat/lon need the stations API",
    }


class DatasetSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # the shared datasets folder next to the repository; relative to the project root,
    # or absolute
    root: str = "../datasets"
    intel_lab: IntelLabSettings = IntelLabSettings()
    nab: NabSettings = NabSettings()
    array_of_things: ArrayOfThingsSettings = ArrayOfThingsSettings()
    traffic_speeds: TrafficSpeedsSettings = TrafficSpeedsSettings()
    uk_traffic: UkTrafficSettings = UkTrafficSettings()
    uk_flood: UkFloodSettings = UkFloodSettings()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid")

    preprocess: PreprocessSettings = PreprocessSettings()
    static_check: StaticCheckSettings = StaticCheckSettings()
    inference: InferenceSettings = InferenceSettings()
    elasticsearch: ElasticsearchSettings = ElasticsearchSettings()
    datasets: DatasetSettings = DatasetSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        *args: PydanticBaseSettingsSource,
        **kwargs: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # YAML only: init arguments, env vars and dotenv are left out on purpose
        override = os.environ.get("GUARDIAN_CONFIG")
        if override:
            path = Path(override)
            # the YAML source skips a missing file; an explicitly named one is a mistake
            if not path.is_file():
                raise FileNotFoundError(f"GUARDIAN_CONFIG file not found: {path}")
        else:
            root = find_project_root()
            if root is None:  # no repository around (installed package): use defaults
                return ()
            path = root / "config" / "settings.yaml"
        return (YamlConfigSettingsSource(settings_cls, yaml_file=path),)


@cache
def get_settings() -> Settings:
    return Settings()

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
        "bus_count": "Chicago metadata; 0 marks a row with no measurement",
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


class UsgsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "usgs_water"
    pattern: str = "*.rdb"
    # parameter code -> (type, unit); the units are in each file's header
    parameters: dict[str, tuple[str, str]] = {
        "00010": ("water_temperature", "°C"),
        "00065": ("gage_height", "ft"),
        "00095": ("specific_conductance", "µS/cm"),
        "00300": ("dissolved_oxygen", "mg/L"),
        "00400": ("ph", "pH"),
        "63680": ("turbidity", "FNU"),
        "99133": ("nitrate_nitrite", "mg/L"),
        "99137": ("nitrate", "mg/L"),
        "32295": ("fdom", "µg/L"),
        "32315": ("chlorophyll_fluorescence", "RFU"),
        "32321": ("phycocyanin_fluorescence", "RFU"),
    }
    # tz_cd -> UTC offset
    time_zones: dict[str, str] = {
        "EST": "-05:00",
        "EDT": "-04:00",
        "CST": "-06:00",
        "CDT": "-05:00",
        "MST": "-07:00",
        "MDT": "-06:00",
        "PST": "-08:00",
        "PDT": "-07:00",
    }
    skipped: dict[str, str] = {
        "00060": "discharge, computed from gage height",
        "72137": "tidally filtered discharge, computed",
        "63160": "water level elevation, gage height plus a datum",
        "72147": "depth of the sensor below the surface (housekeeping)",
        "72255": "mean velocity computed for discharge",
        "80297": "sediment load computed by regression",
        "99246": "prediction limit of a regression",
        "99247": "prediction limit of a regression",
        "99409": "sediment concentration estimated by regression",
        "_cd": "qualifier columns (only P, provisional)",
    }


class NoaaTidesSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "noaa_tides"
    pattern: str = "*_*.csv"  # <station>_<product>.csv
    # product -> value column -> (type, unit); metric, as the values show (CO-OPS
    # units=metric: mb, °C, m, m/s)
    products: dict[str, dict[str, tuple[str, str]]] = {
        "air_pressure": {"Pressure": ("air_pressure", "mb")},
        "air_temperature": {"Air Temperature": ("air_temperature", "°C")},
        "water_temperature": {"Water Temperature": ("water_temperature", "°C")},
        "water_level": {"Water Level": ("water_level", "m")},
        "wind": {
            "Speed": ("wind_speed", "m/s"),
            "Direction": ("wind_direction", "°"),
            "Gust": ("wind_gust", "m/s"),
        },
    }
    # flag column set to 1 -> label, checked in this order (CO-OPS response help):
    # X/N max/min expected exceeded, L water level limit, R rate of change, F flat
    flag_labels: dict[str, Anomalies] = {
        "X": Anomalies.OUT_OF_RANGE,
        "N": Anomalies.OUT_OF_RANGE,
        "L": Anomalies.OUT_OF_RANGE,
        "R": Anomalies.SENSOR_MALFUNCTION,
        "F": Anomalies.SENSOR_MALFUNCTION,
    }
    skipped: dict[str, str] = {
        "Sigma": "spread of the 1 s samples, not a measurement",
        "O or I (for verified)": "a count of samples outside 3 sigma, not a flag",
        "Quality": "preliminary or verified",
        "Direction (second)": "compass text of the numeric direction",
    }


class BellingeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "bellinge"
    # cleaned SCADA series: <location>_<measurement>_<system>p<period>_proc_v6.csv
    cleaned_zip: str = "2_cleaned_data.zip"
    file_pattern: str = (
        r"(?P<location>[A-Z0-9]+)_(?:(?P<measurement>[A-Za-z0-9]+)_)?"
        r"(?P<system>iFix|System2000|Danova)p(?P<period>\d+)_proc_v6\.csv"
    )
    measurements: tuple[str, ...] = (
        "Level1",
        "Level2",
        "LevelBasin",
        "LevelInlet",
        "LevelPS",
    )
    danova_measurement: str = "Level"  # Danova files name no measurement
    level_kind: str = "water_depth"
    level_unit: str = "m"  # 2_Sensordata_v2.pdf; both systems give 0-2 m after cleaning
    skip_flags: tuple[str, ...] = ("ffill", "stamp", "man_remove")
    # flag -> label, checked in this order after the skip flags
    flag_labels: dict[str, Anomalies] = {
        "outbound": Anomalies.OUT_OF_RANGE,
        "frozen": Anomalies.SENSOR_MALFUNCTION,
        "frozen_high": Anomalies.SENSOR_MALFUNCTION,
        "outlier": Anomalies.SENSOR_MALFUNCTION,
    }
    # rain gauges: zip member -> (station, time format)
    gauges_zip: str = "3a_Raingauges.zip"
    gauges: dict[str, tuple[str, str]] = {
        "#3a_Raingauges/5425_ts.txt": ("5425", "%Y-%m-%d %H:%M:%S"),
        "#3a_Raingauges/5427_ts.txt": ("5427", "%Y-%m-%d %H:%M:%S"),
        "#3a_Raingauges/Aabakken_bellinge_vandvaerk_v2_ts.txt": (
            "aabakken",
            "%d-%m-%Y %H:%M:%S",
        ),
    }
    gauge_kind: str = "rain_intensity"
    gauge_unit: str = "µm/s"  # the _ts.txt header: mu-m/sec
    # a gauge's periods with no or unaccepted data (UTC): readings inside are skipped
    period_files: tuple[str, ...] = (
        "_missing_data.txt",
        "_planned_closing_and_not_accepted_data.txt",
    )
    period_line: str = r"^(\d{8} \d{2}:\d{2})\s+(\d{8} \d{2}:\d{2})"  # start, stop
    period_time_format: str = "%Y%m%d %H:%M"
    skipped: dict[str, str] = {
        "position": "throttle position: a gate actuator, not a sensor",
        "G71F68Yp1": "pump (power and flow), not a level sensor",
        "value_no_errors": "derived from raw_value and the flags",
        "depth_s": "derived from raw_value",
        "level": "depth plus the 0-point",
        ".kmd": "the same rain series in an undocumented format",
        "location": "coordinates are UTM: converting needs a new dependency",
    }


class ChicagoBeachSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "chicago_beach"
    time_column: str = "Measurement Timestamp"
    time_format: str = "%m/%d/%Y %I:%M:%S %p"
    # no-data sentinels, matched by value: -100000 in any column; 999.9 only in the
    # wind columns (999.9 hPa is a real pressure there, about as common as 999.8)
    missing: tuple[str, ...] = ("-100000",)
    column_missing: dict[str, tuple[str, ...]] = {
        "Wind Speed": ("999.9",),
        "Maximum Wind Speed": ("999.9",),
    }
    # file -> (station column, column -> (type, unit)); units from the Chicago Data
    # Portal column descriptions
    files: dict[str, tuple[str, dict[str, tuple[str, str]]]] = {
        "water_sensors.csv": (
            "Beach Name",
            {
                "Water Temperature": ("water_temperature", "°C"),
                "Turbidity": ("turbidity", "NTU"),
                "Transducer Depth": ("transducer_depth", "m"),
                "Wave Height": ("wave_height", "m"),
                "Wave Period": ("wave_period", "s"),
            },
        ),
        "weather_stations.csv": (
            "Station Name",
            {
                "Air Temperature": ("air_temperature", "°C"),
                "Wet Bulb Temperature": ("wet_bulb_temperature", "°C"),
                "Humidity": ("humidity", "%"),
                "Rain Intensity": ("rain_intensity", "mm/h"),
                "Interval Rain": ("interval_rain", "mm"),
                "Wind Direction": ("wind_direction", "°"),
                "Wind Speed": ("wind_speed", "m/s"),
                "Maximum Wind Speed": ("max_wind_speed", "m/s"),
                "Barometric Pressure": ("barometric_pressure", "hPa"),
                "Solar Radiation": ("solar_radiation", "W/m²"),
            },
        ),
    }
    skipped: dict[str, str] = {
        "Battery Life": "housekeeping",
        "Heading": "housekeeping: the wind unit's heading",
        "Precipitation Type": "categorical",
        "Total Rain": "cumulative of Interval Rain since midnight",
        "Measurement Timestamp Label": "text copy of the timestamp",
        "Measurement ID": "record id",
    }


class GridFrequencySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "grid_frequency"
    # FrequencyData__<station>__<file>; the Numbers.txt summaries are not data
    patterns: tuple[str, ...] = (
        "FrequencyData__*__*.csv",
        "FrequencyData__*__*_100ms.zip",
    )
    # station keys left out (matched case-insensitively inside the key)
    skipped_keys: dict[str, str] = {
        "sync01": "a 1 s copy of the 100 ms DE_KA, DE_OL, PT_LI, TUR_IS recordings",
        "solar_eclipse": "no timestamps",
    }
    # quality indicator 1 = invalid, 2 = interpolated (Jumar et al., Table 3)
    bad_qi: tuple[str, ...] = ("1", "2")
    kind: str = "frequency_deviation"
    unit: str = "mHz"  # f - f_nominal, the paper's Table 2; times are UTC
    skipped: dict[str, str] = {
        "reference columns": "the DE_KA series repeated in other stations' files",
    }


class EttSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "ett_transformer"
    files: dict[str, str] = {"ETTm1.csv": "transformer1", "ETTm2.csv": "transformer2"}
    # loads (high/middle/low useful and useless) and oil temperature: type = lower case
    columns: tuple[str, ...] = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
    unit: str = "unknown"  # the ETT release states no units


class UciAirQualitySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "uci_air_quality"
    zip_file: str = "data.zip"
    member: str = "AirQualityUCI.csv"
    time_format: str = "%d/%m/%Y %H.%M.%S"
    station: str = "multisensor"  # one device in an Italian city
    missing: tuple[str, ...] = ("-200",)
    # column -> (type, unit), from the UCI page; GT = reference analyser, PT08 = the
    # device's metal-oxide sensor responses (no unit stated)
    columns: dict[str, tuple[str, str]] = {
        "CO(GT)": ("co_gt", "mg/m³"),
        "PT08.S1(CO)": ("pt08_s1_co", "unknown"),
        "NMHC(GT)": ("nmhc_gt", "µg/m³"),
        "C6H6(GT)": ("c6h6_gt", "µg/m³"),
        "PT08.S2(NMHC)": ("pt08_s2_nmhc", "unknown"),
        "NOx(GT)": ("nox_gt", "ppb"),
        "PT08.S3(NOx)": ("pt08_s3_nox", "unknown"),
        "NO2(GT)": ("no2_gt", "µg/m³"),
        "PT08.S4(NO2)": ("pt08_s4_no2", "unknown"),
        "PT08.S5(O3)": ("pt08_s5_o3", "unknown"),
        "T": ("temperature", "°C"),
        "RH": ("humidity", "%"),
    }
    skipped: dict[str, str] = {
        "AH": "absolute humidity, derived from T and RH",
        "trailing columns": "two empty columns after AH",
    }


class UciLoadSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "uci_load_370_meters"
    zip_file: str = "data.zip"
    member: str = "LD2011_2014.txt"
    kind: str = "load"
    unit: str = "kW"  # UCI page: "values in kW of each 15 min"
    skipped: dict[str, str] = {
        "leading zeros": "a meter's zeros before its first reading: not installed yet",
    }


class UciHouseholdSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "uci_household_power"
    zip_file: str = "data.zip"
    member: str = "household_power_consumption.txt"
    time_format: str = "%d/%m/%Y %H:%M:%S"
    station: str = "household"  # one house near Paris
    missing: tuple[str, ...] = ("?",)
    # column -> (type, unit), from the UCI page
    columns: dict[str, tuple[str, str]] = {
        "Global_active_power": ("global_active_power", "kW"),
        "Global_reactive_power": ("global_reactive_power", "kW"),
        "Voltage": ("voltage", "V"),
        "Sub_metering_1": ("sub_metering_1", "Wh"),
        "Sub_metering_2": ("sub_metering_2", "Wh"),
        "Sub_metering_3": ("sub_metering_3", "Wh"),
    }
    skipped: dict[str, str] = {
        "Global_intensity": "current, about active power divided by voltage",
    }


class BeijingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "beijing_air_quality"
    zip_file: str = "data.zip"
    inner_zip: str = "PRSA2017_Data_20130301-20170228.zip"  # the 12 station CSVs
    missing: tuple[str, ...] = ("NA",)
    # column -> (type, unit), from the UCI page
    columns: dict[str, tuple[str, str]] = {
        "PM2.5": ("pm25", "µg/m³"),
        "PM10": ("pm10", "µg/m³"),
        "SO2": ("so2", "µg/m³"),
        "NO2": ("no2", "µg/m³"),
        "CO": ("co", "µg/m³"),
        "O3": ("o3", "µg/m³"),
        "TEMP": ("temperature", "°C"),
        "PRES": ("pressure", "hPa"),
        "DEWP": ("dew_point", "°C"),
        "RAIN": ("rain", "mm"),
        "WSPM": ("wind_speed", "m/s"),
    }
    skipped: dict[str, str] = {
        "No": "row number",
        "wd": "wind direction as compass text (categorical)",
        "year/month/day/hour": "the time",
        "data.csv, test.csv": "stock prices in the same archive, not sensor data",
    }


class JenaSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "jena_weather"
    pattern: str = "mpi_roof_*.zip"  # one CSV per zip, named like the zip
    encoding: str = "latin-1"  # the header's unit symbols (µ, ²) are latin-1
    time_format: str = "%d.%m.%Y %H:%M:%S"
    station: str = "mpi_roof"  # the Max Planck Institute roof station
    missing: tuple[str, ...] = ("-9999", "-9999.00")
    # header -> (type, unit); the units are in the headers
    columns: dict[str, tuple[str, str]] = {
        "p (mbar)": ("pressure", "mbar"),
        "T (degC)": ("temperature", "°C"),
        "rh (%)": ("humidity", "%"),
        "wv (m/s)": ("wind_speed", "m/s"),
        "max. wv (m/s)": ("max_wind_speed", "m/s"),
        "wd (deg)": ("wind_direction", "°"),
        "rain (mm)": ("rain", "mm"),
        "raining (s)": ("raining_time", "s"),
        "SWDR (W/m²)": ("shortwave_radiation", "W/m²"),
        "PAR (µmol/m²/s)": ("par", "µmol/m²/s"),
        "max. PAR (µmol/m²/s)": ("max_par", "µmol/m²/s"),
        "CO2 (ppm)": ("co2", "ppm"),
    }
    skipped: dict[str, str] = {
        "Tpot, Tdew, VPmax, VPact, VPdef, sh, H2OC, rho": "derived from p, T and rh",
        "Tlog": "the logger's own temperature (housekeeping)",
    }


class SensorCommunitySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "sensor_community"
    pattern: str = "*.csv"  # <date>_<model>_sensor_<id>.csv, one day each
    # column -> quantity; type = <model>_<quantity>. P0/P1/P2/P4 follow the network's
    # convention (PM1, PM10, PM2.5, PM4); no data dictionary states it or the units
    columns: dict[str, str] = {
        "pressure": "pressure",
        "temperature": "temperature",
        "humidity": "humidity",
        "P0": "pm1",
        "P1": "pm10",
        "P2": "pm25",
        "P4": "pm4",
        "N05": "number_pm05",
        "N1": "number_pm1",
        "N25": "number_pm25",
        "N4": "number_pm4",
        "N10": "number_pm10",
        "noise_LAeq": "noise_laeq",
        "noise_LA_min": "noise_min",
        "noise_LA_max": "noise_max",
        "counts_per_minute": "counts_per_minute",
        "co2_ppm": "co2",
    }
    unit: str = "unknown"
    skipped: dict[str, str] = {
        "altitude, pressure_sealevel": "empty or derived from pressure",
        "durP1, ratioP1, durP2, ratioP2": "raw pulse timing of the PM sensor",
        "TS": "typical particle size, derived",
        "noise_LA01, noise_LA95": "percentiles of the noise level, derived",
        "hv_pulses, tube, counts, sample_time_ms": "radiation counter housekeeping",
        "location": "location id; lat/lon are kept",
    }


class MelbourneSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = "melbourne"
    microclimate_file: str = "microclimate.csv"
    # column -> type; the City of Melbourne open data API states no units
    microclimate_columns: dict[str, str] = {
        "minimumwinddirection": "wind_direction_min",
        "averagewinddirection": "wind_direction_avg",
        "maximumwinddirection": "wind_direction_max",
        "minimumwindspeed": "wind_speed_min",
        "averagewindspeed": "wind_speed_avg",
        "gustwindspeed": "wind_speed_gust",
        "airtemperature": "air_temperature",
        "relativehumidity": "humidity",
        "atmosphericpressure": "pressure",
        "pm25": "pm25",
        "pm10": "pm10",
        "noise": "noise",
    }
    microclimate_unit: str = "unknown"
    pedestrian_file: str = "pedestrian_counts.csv"
    pedestrian_kind: str = "pedestrian_count"
    pedestrian_unit: str = "people/h"  # the dataset: monthly counts per hour
    skipped: dict[str, str] = {
        "sensorlocation": "location text",
        "direction_1, direction_2": "a split of pedestriancount",
        "id, sensor_name": "record id; one name can cover two counters",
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
    usgs: UsgsSettings = UsgsSettings()
    noaa_tides: NoaaTidesSettings = NoaaTidesSettings()
    bellinge: BellingeSettings = BellingeSettings()
    chicago_beach: ChicagoBeachSettings = ChicagoBeachSettings()
    grid_frequency: GridFrequencySettings = GridFrequencySettings()
    ett: EttSettings = EttSettings()
    uci_air_quality: UciAirQualitySettings = UciAirQualitySettings()
    uci_load: UciLoadSettings = UciLoadSettings()
    uci_household: UciHouseholdSettings = UciHouseholdSettings()
    beijing: BeijingSettings = BeijingSettings()
    jena: JenaSettings = JenaSettings()
    sensor_community: SensorCommunitySettings = SensorCommunitySettings()
    melbourne: MelbourneSettings = MelbourneSettings()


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
        # explicit: Windows would read the file in its own code page ("°" -> "Â°")
        return (
            YamlConfigSettingsSource(
                settings_cls, yaml_file=path, yaml_file_encoding="utf-8"
            ),
        )


@cache
def get_settings() -> Settings:
    return Settings()

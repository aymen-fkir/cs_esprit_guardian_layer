"""Settings for the AI pipeline, read only from config/settings.yaml.

The defaults below equal the shipped file, so tests need no file. Set
GUARDIAN_CONFIG to read another file (it must exist); environment variables
for the fields themselves are not read.
"""

import os
from functools import cache
from pathlib import Path
from typing import Self

from pydantic import BaseModel, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# shortcut: repo-root path from __file__, works for the editable install; upgrade if
# the package is ever installed elsewhere
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "settings.yaml"
METHODS = ("none", "fft", "haar", "db4", "ssa")


class PreprocessSettings(BaseModel):
    default_method: str = "none"

    # decoupling
    min_samples: int = 4  # fewer readings than this give all-zero decoupling features
    haar_levels: int = 3  # also used for db4
    method_keys: dict[str, tuple[str, ...]] = {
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
    }

    # deduplication
    counter_keys: tuple[str, ...] = (
        "duplicate_count",
        "out_of_order_count",
        "replay_count",
        "packet_gap_max",
    )
    # packet_order this far behind the highest seen is reordering; further is a replay
    out_of_order_tolerance: int = 2

    # value features
    value_keys: tuple[str, ...] = (
        "sample_count",
        "has_range",
        "mean",
        "variance",
        "rolling_variance_max",
        "rate_of_change_mean_abs",
        "rate_of_change_max_abs",
        "flatline_ratio",
    )
    rolling_samples: int = 5  # sub-window length for rolling variance
    # the window length: a replay without packet_order (or a bad clock) can carry a
    # timestamp years old, and a 1 s grid back to it would need gigabytes
    max_span_seconds: int = 20

    # spatial deltas
    spatial_keys: tuple[str, ...] = (
        "spatial_delta_mean",
        "spatial_delta_last",
        "neighbor_count",
    )
    neighbors: int = 5  # k nearest, from the report's k-NN (k = 5)
    earth_radius_km: float = 6371.0

    @model_validator(mode="after")
    def check_methods(self) -> Self:
        # PreProcess.decompose calls <method>_features for each of these
        missing = set(METHODS) - set(self.method_keys)
        if missing:
            raise ValueError(f"method_keys is missing {sorted(missing)}")
        if self.default_method not in self.method_keys:
            raise ValueError(f"default_method {self.default_method!r} is unknown")
        return self


class InferenceSettings(BaseModel):
    model_file: str = "model.json"  # XGBoost's own format: no pickle, safe to load
    meta_file: str = "meta.json"
    default_threshold: float = 0.5  # same as the research (research/general_model)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid")

    preprocess: PreprocessSettings = PreprocessSettings()
    inference: InferenceSettings = InferenceSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        *args: PydanticBaseSettingsSource,
        **kwargs: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # YAML only: init arguments, env vars and dotenv are left out on purpose
        override = os.environ.get("GUARDIAN_CONFIG")
        path = Path(override) if override else DEFAULT_CONFIG
        # the YAML source skips a missing file; an explicitly named one is a mistake
        if override and not path.is_file():
            raise FileNotFoundError(f"GUARDIAN_CONFIG file not found: {path}")
        return (YamlConfigSettingsSource(settings_cls, yaml_file=path),)


@cache
def get_settings() -> Settings:
    return Settings()

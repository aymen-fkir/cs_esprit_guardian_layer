"""Settings of the research notebooks, read from config/research.yaml.

Every plain constant of the old research notebook lives in the YAML, grouped by
section; the file is the only place the values are written. Values the project's own
settings already hold (``get_settings()``, ``get_dataset_settings()``) are not copied
here: the research code reads them from there. Set GUARDIAN_RESEARCH_CONFIG to read
another file (it must exist).
"""

import os
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    field_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from guardian_layer.utils.helpers import find_project_root

# how the window chunks become rows: Sensor objects or the chunk arrays (#169)
TableRunnerName = Literal["objects", "arrays"]


class CommonSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    datasets: tuple[str, ...]
    reported_only: tuple[str, ...]
    first_sources: tuple[str, ...]
    window_seconds: int
    injection_seed: int
    injection_seeds: tuple[int, ...]
    model_seeds: tuple[int, ...]
    max_workers: int
    methods: tuple[str, ...]
    model_dir: str
    classes: tuple[str, ...]
    spoof_classes: tuple[str, ...]


class EvaluationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lof_max_train: int
    seeds: tuple[int, ...]
    sensors: int
    duration: int
    anomaly_rate: FiniteFloat
    stuck_run: int
    thresholds: tuple[FiniteFloat, ...]
    sensor_counts: tuple[int, ...]
    warmup: int
    repeats: int
    slide_seconds: int


class OptimizationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    extra_keys: tuple[str, ...]
    source_keys: tuple[str, ...]
    ratio_floor: FiniteFloat
    bigger: dict[str, int]
    fusion: tuple[str, ...]
    unseen_variants: tuple[str, ...]
    transfer_variants: tuple[str, ...]
    spoof_variants: dict[str, dict[str, str | tuple[str, ...]]]
    validation_share: FiniteFloat
    keep_margin: FiniteFloat
    keep_ignored: tuple[str, ...]
    tuning_grid: tuple[dict[str, int | FiniteFloat], ...]


class ShortWindowSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    short_sources: tuple[str, ...]
    generator_train_seeds: tuple[int, ...]
    short_model_dir: str
    cache_version: int
    short_params: dict[str, int | FiniteFloat | str]
    rate_sources: dict[str, str]
    source_rate: dict[str, FiniteFloat]
    twin_sensors: int
    false_alarm_budget: FiniteFloat
    table_runner: TableRunnerName


class LongWindowSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    long_sources: tuple[str, ...]
    new_features: dict[str, tuple[str, ...]]
    long_model_dir: str
    false_alarms_per_sensor_day: FiniteFloat
    long_workers: int
    long_cache_version: int
    live_hours: int
    long_only: tuple[str, ...]
    table_runner: TableRunnerName


class CleaningSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    clean_window: int
    ema_alpha: FiniteFloat
    tuned_row: str
    baseline_name: str
    tune_seed: int
    edge_steps: int
    stage_ratios: tuple[FiniteFloat, ...]
    stage_scales: tuple[FiniteFloat, ...]
    stage_jumps: tuple[FiniteFloat, ...]
    long_tune_seed: int
    long_tune_window: FiniteFloat
    long_edge_steps: int
    other_mode: dict[str, str]


class RecheckSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    recheck_floor: FiniteFloat
    recall_floor: FiniteFloat
    false_alarm_floor: FiniteFloat
    noise_keys: tuple[str, ...]
    matched_title: str


class ParallelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workers: PositiveInt | None
    worker_base_gb: FiniteFloat = Field(gt=0)
    # per table runner: a window's readings as Sensor objects or as arrays
    window_reading_gb: dict[TableRunnerName, Annotated[FiniteFloat, Field(gt=0)]]
    chunk_reading_gb: FiniteFloat = Field(gt=0)
    memory_share: FiniteFloat = Field(gt=0, le=1)
    chunks_per_worker: PositiveInt
    polars_threads: PositiveInt
    blas_threads: PositiveInt

    @field_validator("window_reading_gb")
    @classmethod
    def require_all_runners(
        cls, value: dict[TableRunnerName, float]
    ) -> dict[TableRunnerName, float]:
        missing = sorted(set(get_args(TableRunnerName)) - value.keys())
        if missing:
            raise ValueError(f"missing window_reading_gb entries: {missing}")
        return value


class ResearchSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid", frozen=True)

    common: CommonSettings
    evaluation: EvaluationSettings
    optimization: OptimizationSettings
    short_window: ShortWindowSettings
    long_window: LongWindowSettings
    cleaning: CleaningSettings
    recheck: RecheckSettings
    parallel: ParallelSettings

    @property
    def generator_duration(self) -> int:
        """Seconds per generator run: the same as the evaluation's duration."""
        return self.evaluation.duration

    @property
    def live_source(self) -> str:
        """The 10 readings/s source, as the Twin's live stream: the saved model keeps
        its threshold."""
        return self.short_window.short_sources[1]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        *args: PydanticBaseSettingsSource,
        **kwargs: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # init arguments only: read_research_settings() passes the YAML's values in
        return (init_settings,)


def read_research_settings() -> ResearchSettings:
    """config/research.yaml, or the file GUARDIAN_RESEARCH_CONFIG names, as settings."""
    override = os.environ.get("GUARDIAN_RESEARCH_CONFIG")
    if override:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"GUARDIAN_RESEARCH_CONFIG file not found: {path}")
    else:
        root = find_project_root()
        if root is None:
            raise FileNotFoundError("research settings need the repository checkout")
        path = root / "config" / "research.yaml"
    # explicit: Windows would read the file in its own code page
    yaml = YamlConfigSettingsSource(
        ResearchSettings, yaml_file=path, yaml_file_encoding="utf-8"
    )
    return ResearchSettings(**yaml())


_lock = Lock()
_settings: ResearchSettings | None = None


def get_research_settings() -> ResearchSettings:
    """The settings, read once; the lock makes the check and the read one step."""
    global _settings
    with _lock:
        if _settings is None:
            _settings = read_research_settings()
        return _settings


def reset_research_settings() -> None:
    """Forget the cached settings (tests, or after changing the environment)."""
    # imported here: optimization imports this module
    from research.shared.optimization import decoupling_keys, table_keys

    global _settings
    with _lock:
        _settings = None
    decoupling_keys.cache_clear()
    table_keys.cache_clear()

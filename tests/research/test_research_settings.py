"""The research settings hold every plain constant of the old notebook (#134)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from guardian_layer.utils.helpers import find_project_root

# notebook constant -> dotted path in ResearchSettings
NAME_TO_FIELD: dict[str, str] = {
    "ANOMALY_RATE": "evaluation.anomaly_rate",
    "BASELINE_NAME": "cleaning.baseline_name",
    "BIGGER": "optimization.bigger",
    "CACHE_VERSION": "short_window.cache_version",
    "CLASSES": "common.classes",
    "CLEAN_WINDOW": "cleaning.clean_window",
    "DATASETS": "common.datasets",
    "DURATION": "evaluation.duration",
    "EDGE_STEPS": "cleaning.edge_steps",
    "EMA_ALPHA": "cleaning.ema_alpha",
    "EXTRA_KEYS": "optimization.extra_keys",
    "FALSE_ALARMS_PER_SENSOR_DAY": "long_window.false_alarms_per_sensor_day",
    "FALSE_ALARM_BUDGET": "short_window.false_alarm_budget",
    "FALSE_ALARM_FLOOR": "recheck.false_alarm_floor",
    "FIRST_SOURCES": "common.first_sources",
    "FUSION": "optimization.fusion",
    "GENERATOR_DURATION": "generator_duration",
    "GENERATOR_TRAIN_SEEDS": "short_window.generator_train_seeds",
    "INJECTION_SEED": "common.injection_seed",
    "INJECTION_SEEDS": "common.injection_seeds",
    "KEEP_IGNORED": "optimization.keep_ignored",
    "KEEP_MARGIN": "optimization.keep_margin",
    "LIVE_HOURS": "long_window.live_hours",
    "LIVE_SOURCE": "live_source",
    "LOF_MAX_TRAIN": "evaluation.lof_max_train",
    "LONG_CACHE_VERSION": "long_window.long_cache_version",
    "LONG_EDGE_STEPS": "cleaning.long_edge_steps",
    "LONG_MODEL_DIR": "long_window.long_model_dir",
    "LONG_ONLY": "long_window.long_only",
    "LONG_SOURCES": "long_window.long_sources",
    "LONG_TUNE_SEED": "cleaning.long_tune_seed",
    "LONG_TUNE_WINDOW": "cleaning.long_tune_window",
    "LONG_WORKERS": "long_window.long_workers",
    "MATCHED_TITLE": "recheck.matched_title",
    "MAX_WORKERS": "common.max_workers",
    "METHODS": "common.methods",
    "MODEL_DIR": "common.model_dir",
    "MODEL_SEEDS": "common.model_seeds",
    "NEW_FEATURES": "long_window.new_features",
    "NOISE_KEYS": "recheck.noise_keys",
    "OTHER_MODE": "cleaning.other_mode",
    "RATE_SOURCES": "short_window.rate_sources",
    "RATIO_FLOOR": "optimization.ratio_floor",
    "RECALL_FLOOR": "recheck.recall_floor",
    "RECHECK_FLOOR": "recheck.recheck_floor",
    "REPEATS": "evaluation.repeats",
    "REPORTED_ONLY": "common.reported_only",
    "SEEDS": "evaluation.seeds",
    "SENSORS": "evaluation.sensors",
    "SENSOR_COUNTS": "evaluation.sensor_counts",
    "SHORT_MODEL_DIR": "short_window.short_model_dir",
    "SHORT_PARAMS": "short_window.short_params",
    "SHORT_SOURCES": "short_window.short_sources",
    "SLIDE_SECONDS": "evaluation.slide_seconds",
    "SOURCE_KEYS": "optimization.source_keys",
    "SOURCE_RATE": "short_window.source_rate",
    "SPOOF_CLASSES": "common.spoof_classes",
    "SPOOF_VARIANTS": "optimization.spoof_variants",
    "STAGE_JUMPS": "cleaning.stage_jumps",
    "STAGE_RATIOS": "cleaning.stage_ratios",
    "STAGE_SCALES": "cleaning.stage_scales",
    "STUCK_RUN": "evaluation.stuck_run",
    "THRESHOLDS": "evaluation.thresholds",
    "TRANSFER_VARIANTS": "optimization.transfer_variants",
    "TUNED_ROW": "cleaning.tuned_row",
    "TUNE_SEED": "cleaning.tune_seed",
    "TUNING_GRID": "optimization.tuning_grid",
    "TWIN_SENSORS": "short_window.twin_sensors",
    "UNSEEN_VARIANTS": "optimization.unseen_variants",
    "VALIDATION_SHARE": "optimization.validation_share",
    "WARMUP": "evaluation.warmup",
    "WINDOW_SECONDS": "common.window_seconds",
}

# reason -> names; not settings, so they stay out of the YAML
_EXCLUDED_BY_REASON: dict[str, str] = {
    "derived from get_settings() / get_dataset_settings(), read there": (
        "ROOT DEFAULT_METHOD MIN_SAMPLES META_FILE METHOD TYPES FAULT_KINDS "
        "FABRICATED_KINDS KIND_LABELS TRAIN_KINDS SHORT_KINDS MODEL_KINDS GAP_WINDOWS "
        "BASE_KEYS VALUE_KEYS COUNTER_KEYS SHAPE_KEYS Z_KEYS RZ_KEYS NATIVE_KEYS "
        "WIDE_KEYS SHORT_MODEL_KEYS DECOUPLING_KEYS TABLE_KEYS UNIT_POWER TYPE_CODES "
        "KALMAN_PROCESS_RATIO KALMAN_MODES KALMAN_NOISES LONG_KEYS LONG_KINDS "
        "REUSE_KEYS LONG_COLUMNS LONG_EXTRA_METHODS LONG_EXTRA WIDE_LONG_COLUMNS "
        "LONG_HAAR LONG_NATIVE INCUMBENT_LONG"
    ),
    "imported from guardian_layer or mocks, not a research choice": (
        "LABELS VALUE_ANOMALIES PACKET_ANOMALIES SENSOR_TYPES"
    ),
    "built from the code or the project's settings by a later task": (
        "SETUPS NORMALIZATIONS DECOUPLING_GROUPS OPTIMIZE_VARIANTS CURRENT_SHORT "
        "CLEAN_ROWS"
    ),
    "mutable runtime state; Task 3 turns it into a cache object": "FAST_SENSORS",
    "ordered the per-source long pool, gone with the chunk pool (#134)": "LONG_FIRST",
}
EXCLUDED: dict[str, str] = {
    name: reason
    for reason, names in _EXCLUDED_BY_REASON.items()
    for name in names.split()
}


def load_constants() -> dict[str, Any]:
    root = find_project_root()
    assert root is not None
    path = root / "tests" / "research" / "fixtures" / "baseline_134.json"
    return json.loads(path.read_text(encoding="utf-8"))["constants"]


def resolve(settings: object, dotted: str) -> Any:
    value: Any = settings
    for part in dotted.split("."):
        value = getattr(value, part)
    if isinstance(value, BaseModel):
        value = value.model_dump()
    # tuples become lists and keys strings, as in the fixture
    return json.loads(json.dumps(value))


def test_every_constant_is_mapped_or_excluded() -> None:
    constants = load_constants()
    covered = set(NAME_TO_FIELD) | set(EXCLUDED)
    assert set(constants) - covered == set()
    assert set(NAME_TO_FIELD) & set(EXCLUDED) == set()
    assert covered - set(constants) == set()


def test_settings_match_notebook_constants(
    assert_same_ordered: Callable[[object, object], None],
) -> None:
    from research.shared.settings import get_research_settings

    settings = get_research_settings()
    constants = load_constants()
    # json.dumps keeps dict key order, so this also pins the notebook's order
    assert_same_ordered(
        {name: resolve(settings, field) for name, field in NAME_TO_FIELD.items()},
        {name: constants[name] for name in NAME_TO_FIELD},
    )


def test_config_env_var_names_another_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from research.shared.settings import get_research_settings, read_research_settings

    root = find_project_root()
    assert root is not None
    text = (root / "config" / "research.yaml").read_text(encoding="utf-8")
    other = tmp_path / "other.yaml"
    other.write_text(text.replace("max_workers: 8", "max_workers: 3"), encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_RESEARCH_CONFIG", str(other))
    assert read_research_settings().common.max_workers == 3
    assert get_research_settings() is get_research_settings()
    monkeypatch.setenv("GUARDIAN_RESEARCH_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        read_research_settings()


def test_parallel_settings_defaults() -> None:
    from research.shared.settings import get_research_settings

    assert get_research_settings().parallel.workers is None

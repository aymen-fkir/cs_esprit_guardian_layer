"""The long-window model's tables and their cache (#96 part 2), moved out of the
notebook.

Section 9 of the old notebook, first half, plus the wide long builder of section 13
(``wide_long_window`` and the ``wide_long_columns`` it fills), which the cache key
reads. ``long_scoring`` fits, reports and runs the model on these tables.
"""

import dataclasses
import hashlib
import json
import logging
from functools import partial
from pathlib import Path
from typing import Any, cast

from guardian_layer.ai.datasets.windows import LabelledWindows, process_window
from guardian_layer.models.dataset import Process
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import (
    LongPreProcess,
    process_long_window,
)
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import LongWindowSettings, get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import Sensor, SourceReadings, WindowDataset
from research.shared.cache import load_pickle, save_pickle
from research.shared.data import join_parts, read_key, source_readings
from research.shared.parallel import sized_pool
from research.shared.paths import cache_root
from research.shared.settings import get_research_settings
from research.shared.short_window import base_keys


def long_keys() -> tuple[str, ...]:
    """The long-window model's own (lw_) columns."""
    return tuple(get_settings().preprocess.long_keys)


def long_kinds() -> tuple[str, ...]:
    """The kinds injected into the long windows."""
    injection = get_dataset_settings().long_injection
    return (*injection.fault_kinds, *injection.fabricated_kinds)


def reuse_keys() -> tuple[str, ...]:
    """The long keys without the long-only features (``new_features``)."""
    dropped = get_research_settings().long_window.new_features.values()
    return tuple(key for key in long_keys() if not any(key in keys for keys in dropped))


def long_columns() -> tuple[str, ...]:
    """One build, two column sets: the long rows, then section 4's (sample_count
    among them)."""
    return (*long_keys(), *base_keys())


def long_extra_methods() -> tuple[str, ...]:
    """The long-window decoupling methods beside the shipped one: their lw_ columns
    are research only, built by wide_long_window into the wide long tables."""
    native = get_settings().preprocess.native_method
    return tuple(method for method in ("fft", "haar", "db4", "ssa") if method != native)


def long_extra() -> tuple[str, ...]:
    method_keys = get_settings().preprocess.method_keys
    return tuple(
        f"lw_{key}" for method in long_extra_methods() for key in method_keys[method]
    )


def wide_long_columns() -> tuple[str, ...]:
    return (*long_columns(), *long_extra())


def window_name(window_seconds: float) -> str:
    return f"{int(window_seconds // 3600)}h"


def long_source(name: str) -> SourceReadings:
    """The source read for the long windows: only Array of Things is read another way
    (24 h blocks, every 1,801 h); the others reuse section 1's file."""
    dataset_settings = get_dataset_settings()
    settings = dataset_settings.long_window(
        get_settings().long_window.window_seconds[0]
    )
    sampled = read_key(name, settings) != read_key(name, dataset_settings)
    return source_readings(name, settings, ".long" if sampled else "")


def long_and_base(
    long_preprocess: LongPreProcess,
    preprocessor: PreProcess,
    decompose: Decompose,
    method: str,
    window: list[Sensor],
) -> dict[str, dict[str, float]]:
    """process_long_window's rows and process_window's, of the same window."""
    base_rows = process_window(preprocessor, decompose, method, window)
    long_rows = process_long_window(
        long_preprocess, preprocessor, decompose, method, window
    )
    return {
        sensor_id: base_rows[sensor_id] | row for sensor_id, row in long_rows.items()
    }


def long_decoupling(
    long_preprocess: LongPreProcess, readings: list[Sensor], methods: tuple[str, ...]
) -> dict[str, float]:
    """One sensor's lw_ decoupling columns of these methods, on the same cleaned robust
    z grid long_features decouples (all 0.0 under min_samples filled points)."""
    pre = long_preprocess.preprocessor
    times, raw = pre.sensor_series(readings)
    _, grid, filled = long_preprocess.time_grid(times, raw)
    columns = {
        f"lw_{key}": 0.0
        for method in methods
        for key in pre.settings.method_keys[method]
    }
    if filled < pre.settings.min_samples:
        return columns
    robust = pre.robust_z(long_preprocess.clean(grid))
    for method in methods:
        decoupled = pre.scale_free_decoupling(long_preprocess.decompose, method, robust)
        columns |= {f"lw_{key}": value for key, value in decoupled.items()}
    return columns


def wide_long_window(
    long_preprocess: LongPreProcess,
    preprocessor: PreProcess,
    decompose: Decompose,
    method: str,
    window: list[Sensor],
) -> dict[str, dict[str, float]]:
    """long_and_base's rows plus the long_extra columns of each sensor."""
    rows = long_and_base(long_preprocess, preprocessor, decompose, method, window)
    pre = long_preprocess.preprocessor
    by_sensor: dict[str, list[Sensor]] = {}
    for reading in long_preprocess.unique_readings(pre.finite(window)):
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
    for sensor_id, readings in by_sensor.items():
        rows[sensor_id] |= long_decoupling(
            long_preprocess, readings, long_extra_methods()
        )
    return rows


def quiet_long_logs() -> None:
    """Keep the long builds' per-window log lines out (set in the process that runs
    the windows: a pool worker)."""
    # one line per window from process_long_window: keep them out; process_window
    # (section 4's columns) drops a long window's far packet orders with a warning
    # each, its 20 s behaviour kept as it is for the Intel-only comparison
    logging.getLogger("guardian_layer.pipelines.long_preprocess").setLevel(
        logging.WARNING
    )
    logging.getLogger("guardian_layer.pipelines.preprocess").setLevel(logging.ERROR)


def quietly(
    process: Process,
    preprocessor: PreProcess,
    decompose: Decompose,
    method: str,
    window: list[Sensor],
) -> dict[str, dict[str, float]]:
    """``process`` of the window, with the long builds' log lines kept out."""
    quiet_long_logs()
    return process(preprocessor, decompose, method, window)


def long_part(
    name: str,
    window_seconds: float,
    injection_seed: int,
    long_window: LongWindowSettings | None = None,
    wide: bool = False,
) -> WindowDataset | None:
    """One source's long windows, faults injected with this seed, built with these
    long-window settings (their cleaning: section 12); None when it has no clean
    window to inject into (printed). Its window chunks run in the chunk pool; the
    cached readings are trusted."""
    if long_window is None:
        long_window = get_settings().long_window
    long_preprocess = LongPreProcess(PreProcess(), Decompose(), long_window)
    builder = LabelledWindows(
        get_dataset_settings().long_window(window_seconds), method="none"
    )
    # wide (section 13): also every long decoupling candidate
    process = partial(wide_long_window if wide else long_and_base, long_preprocess)
    data = long_source(name)  # a read error stops long_table, as before
    pool = sized_pool(builder, data)
    try:
        return builder.build(
            data,
            injection_seed,
            long_kinds(),
            partial(quietly, process),
            wide_long_columns() if wide else long_columns(),
            chunks=pool.chunks,
            run=pool.run,
            trusted=True,
        )
    except ValueError as error:  # no clean sensor-window with min_samples readings
        print(f"{name} {window_name(window_seconds)}: skipped: {error}", flush=True)
        return None


def long_table_path(
    window_seconds: float,
    injection_seed: int,
    sources: tuple[str, ...],
    long_window: LongWindowSettings | None = None,
    wide: bool = False,
) -> Path:
    """Where long_table is cached, keyed by everything it reads."""
    if long_window is None:
        long_window = get_settings().long_window
    read = json.dumps(
        [
            get_research_settings().long_window.long_cache_version,
            # where the readings are read from is no key: a Parquet copy gives the
            # same readings as the raw files (#158)
            get_dataset_settings()
            .long_window(window_seconds)
            .model_dump(mode="json", exclude={"parquet"}),
            long_window.model_dump(mode="json"),
            get_settings().preprocess.model_dump(mode="json"),
            sources,
            long_kinds(),
            long_columns(),
            # only when wide: the keys of the tables built before it stay
            *(["wide", wide_long_columns()] if wide else []),
        ],
        sort_keys=True,
    )
    key = hashlib.sha1(read.encode()).hexdigest()[:12]
    name = f"{window_name(window_seconds)}_seed{injection_seed}_{key}.pkl"
    return cache_root() / "long_tables" / name


def long_table(
    window_seconds: float,
    injection_seed: int,
    sources: tuple[str, ...] | None = None,
    long_window: LongWindowSettings | None = None,
    wide: bool = False,
) -> WindowDataset:
    """Every source's long windows of this seed (and long-window settings), joined;
    built one source after another, each split across the chunk pool; cached."""
    settings = get_research_settings().long_window
    if sources is None:
        sources = settings.long_sources
    path = long_table_path(window_seconds, injection_seed, sources, long_window, wide)
    if path.exists():
        # the file holds the table by field name: written by this function only
        return WindowDataset(**cast(dict[str, Any], load_pickle(path)))
    parts = {
        name: long_part(name, window_seconds, injection_seed, long_window, wide)
        for name in sources
    }
    # a source with no clean window to inject into came back as None: left out
    built = {name: part for name, part in parts.items() if part is not None}
    table = join_parts(list(built.values()), list(built))
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {f.name: getattr(table, f.name) for f in dataclasses.fields(table)}
    save_pickle(fields, path)  # an interrupted write is not cached
    return table

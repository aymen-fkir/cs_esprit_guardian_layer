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
import shutil
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast

from guardian_layer.ai.datasets.exceptions import NoEligibleWindows
from guardian_layer.ai.datasets.parquet.manifest import current_pair, read_manifest
from guardian_layer.ai.datasets.parquet.reader import parquet_root
from guardian_layer.ai.datasets.screening import CleanScreen
from guardian_layer.ai.datasets.streaming import BlockStreamBuilder, concat_datasets
from guardian_layer.ai.datasets.windows import (
    LabelledWindows,
    process_window,
)
from guardian_layer.models.dataset import Process
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import (
    LongPreProcess,
    process_long_window,
)
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import LongWindowSettings, get_settings
from guardian_layer.utils.dataset_config import DatasetSettings, get_dataset_settings
from guardian_layer.utils.schema import (
    PreparedBlock,
    Sensor,
    SourceReadings,
    StreamPlan,
    WindowDataset,
)
from research.shared.arrays.columns import LongColumns
from research.shared.arrays.registry import make_runner
from research.shared.arrays.schema import LongTableSpec, RunnerInputs, TablePlan
from research.shared.cache import load_pickle, save_pickle
from research.shared.data import data_key, join_parts, source_readings
from research.shared.parallel import ChunkPool, reset_chunk_pool, sized_pool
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
    """The source read for the long windows: Array of Things in 24 h blocks, every
    1,800 h; the others as section 1 reads them."""
    settings = get_dataset_settings().long_window(
        get_settings().long_window.window_seconds[0]
    )
    return source_readings(name, settings)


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
    data: SourceReadings,
    window_seconds: float,
    injection_seed: int,
    long_window: LongWindowSettings | None = None,
    wide: bool = False,
) -> WindowDataset | None:
    """One source's long windows from its readings ``data``, faults injected with
    this seed, built with these long-window settings (their cleaning: section 12);
    None when it has no clean window to inject into (printed). Its window chunks run
    in the chunk pool; the copy's readings are trusted."""
    if long_window is None:
        long_window = get_settings().long_window
    long_preprocess = LongPreProcess(PreProcess(), Decompose(), long_window)
    builder = LabelledWindows(
        get_dataset_settings().long_window(window_seconds),
        method="none",
        screen=CleanScreen(),
    )
    # wide (section 13): also every long decoupling candidate
    process = partial(wide_long_window if wide else long_and_base, long_preprocess)
    keys = wide_long_columns() if wide else long_columns()
    runner_name = get_research_settings().long_window.table_runner
    pool = sized_pool(builder, data, runner_name)
    inputs = RunnerInputs(
        pool,
        LongColumns(long_preprocess, wide, long_extra_methods()),
        builder,
        data,
        keys,
        clean_columns_path(name, window_seconds, long_window, wide),
    )
    try:
        # inside: the seed reuse's fault-free pass refuses a source as build does
        runner = make_runner(runner_name, inputs)
        return builder.build(
            data,
            injection_seed,
            long_kinds(),
            partial(quietly, process),
            keys,
            chunks=pool.chunks,
            run=runner.run,
            trusted=True,
        )
    except ValueError as error:  # no clean sensor-window with min_samples readings
        print(f"{name} {window_name(window_seconds)}: skipped: {error}", flush=True)
        return None


def can_stream_pair(name: str, settings: DatasetSettings) -> bool:
    """Whether ``name`` under ``settings`` has non-overlapping sampled blocks wide
    enough that no window can span a gap between blocks."""
    every_hours, block_hours = current_pair(settings, name)
    if every_hours <= block_hours:
        return False
    window_seconds = settings.injection.window_seconds
    return (
        window_seconds is None or (every_hours - block_hours) * 3600 >= window_seconds
    )


def should_stream(name: str, settings: DatasetSettings) -> bool:
    """Whether to read and build ``name`` block-by-block instead of all at once."""
    if not can_stream_pair(name, settings):
        return False
    entry = read_manifest(parquet_root(settings)).sources.get(name)
    return entry is not None and entry.rows > settings.parquet.stream_above_rows


def long_key(
    window_seconds: float,
    sources: tuple[str, ...],
    long_window: LongWindowSettings,
    wide: bool,
) -> str:
    """The cache key of the long tables of these sources: everything they read but
    the injection seed."""
    dataset_settings = get_dataset_settings().long_window(window_seconds)
    runner = get_research_settings().long_window.table_runner
    data_entries = data_key(sources, dataset_settings)
    streamed = [
        s
        for s in sources
        if can_stream_pair(s, dataset_settings)
        and isinstance(info := data_entries.get(s), dict)
        and isinstance(copy := info.get("copy"), dict)
        and copy.get("rows", 0) > dataset_settings.parquet.stream_above_rows
    ]
    read = json.dumps(
        [
            get_research_settings().long_window.long_cache_version,
            # how the Parquet copy was written is no key: it gives the same
            # readings whatever its part size (#158)
            dataset_settings.model_dump(mode="json", exclude={"parquet"}),
            # a new export of a source changes the readings under the same settings
            data_entries,
            long_window.model_dump(mode="json"),
            get_settings().preprocess.model_dump(mode="json"),
            sources,
            long_kinds(),
            long_columns(),
            # only when wide: the keys of the tables built before it stay
            *(["wide", wide_long_columns()] if wide else []),
            # only for the array runner: the object tables keep their names
            *(["runner", "arrays"] if runner == "arrays" else []),
            # only when any source streams by block: non-streamed keys stay unchanged
            *(["streamed", streamed] if streamed else []),
        ],
        sort_keys=True,
    )
    return hashlib.sha1(read.encode()).hexdigest()[:12]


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
    key = long_key(window_seconds, sources, long_window, wide)
    name = f"{window_name(window_seconds)}_seed{injection_seed}_{key}.pkl"
    return cache_root() / "long_tables" / name


def clean_columns_path(
    name: str, window_seconds: float, long_window: LongWindowSettings, wide: bool
) -> Path:
    """Where the seed reuse caches a source's fault-free columns: the long tables'
    key with this source alone, and no seed (#169)."""
    key = long_key(window_seconds, (name,), long_window, wide)
    file = f"{window_name(window_seconds)}_{name}_{key}.pkl"
    return cache_root() / "long_clean_columns" / file


def clean_block_columns_path(
    name: str,
    block_id: int,
    window_seconds: float,
    long_window: LongWindowSettings,
    wide: bool,
) -> Path:
    """Where the seed reuse caches one streamed block's fault-free columns (#186)."""
    key = long_key(window_seconds, (name,), long_window, wide)
    file = f"{window_name(window_seconds)}_{name}_b{block_id}_{key}.pkl"
    return cache_root() / "long_clean_columns" / file


def _stream_block_group(
    name: str,
    window_seconds: float,
    stream_builder: BlockStreamBuilder,
    plan: StreamPlan,
    prepared: PreparedBlock,
    pool: ChunkPool,
    runner_name: str,
    lw: LongWindowSettings,
    wide: bool,
    group_specs: Sequence[tuple[int, LongTableSpec]],
    block_parts: list[list[WindowDataset]],
) -> None:
    """Build all specs sharing ``(lw, wide)`` on one prepared block."""
    long_preprocess = LongPreProcess(PreProcess(), Decompose(), lw)
    process = partial(wide_long_window if wide else long_and_base, long_preprocess)
    keys = wide_long_columns() if wide else long_columns()
    inputs = RunnerInputs(
        pool,
        LongColumns(long_preprocess, wide, long_extra_methods()),
        stream_builder.builder,
        prepared.data,
        keys,
        clean_block_columns_path(
            name, prepared.block.block_id, window_seconds, lw, wide
        ),
        require_eligible=False,
        groups=prepared.groups,
    )
    runner = make_runner(runner_name, inputs)
    kinds = long_kinds()
    for spec_idx, spec in group_specs:
        part = stream_builder.build_block(
            plan,
            prepared,
            spec.seed,
            kinds,
            partial(quietly, process),
            keys,
            chunks=pool.chunks,
            run=runner.run,
            trusted=True,
        )
        block_parts[spec_idx].append(part)


def _group_specs_by_config(
    specs: Sequence[LongTableSpec],
) -> list[tuple[LongWindowSettings, bool, list[tuple[int, LongTableSpec]]]]:
    """Group table specs by hashable ``(long_window_json, wide)`` key."""
    default_lw = get_settings().long_window
    grouped: dict[
        tuple[str, bool],
        tuple[LongWindowSettings, bool, list[tuple[int, LongTableSpec]]],
    ] = {}
    for spec_idx, spec in enumerate(specs):
        lw = default_lw if spec.long_window is None else spec.long_window
        key = (lw.model_dump_json(), spec.wide)
        if key not in grouped:
            grouped[key] = (lw, spec.wide, [])
        grouped[key][2].append((spec_idx, spec))
    return list(grouped.values())


def stream_long_source(
    name: str,
    window_seconds: float,
    specs: Sequence[LongTableSpec],
) -> list[WindowDataset | None]:
    """Build every ``spec``'s long table for a large sampled source block-by-block,
    preparing and screening each block once across seeds (#186)."""
    if not specs:
        return []
    builder = LabelledWindows(
        get_dataset_settings().long_window(window_seconds),
        method="none",
        screen=CleanScreen(),
    )
    stream_builder = BlockStreamBuilder(builder)
    try:
        plan = stream_builder.plan(name)
    except NoEligibleWindows as error:
        print(f"{name} {window_name(window_seconds)}: skipped: {error}", flush=True)
        return [None] * len(specs)

    groups = _group_specs_by_config(specs)
    runner_name = get_research_settings().long_window.table_runner
    block_parts: list[list[WindowDataset]] = [[] for _ in specs]
    for block in plan.non_empty_blocks:
        prepared: PreparedBlock | None = None
        try:
            prepared = stream_builder.prepare_block(plan, block)
            pool = sized_pool(builder, prepared.data, runner_name)
            for lw, wide, group_specs in groups:
                _stream_block_group(
                    name,
                    window_seconds,
                    stream_builder,
                    plan,
                    prepared,
                    pool,
                    runner_name,
                    lw,
                    wide,
                    group_specs,
                    block_parts,
                )
        finally:
            del prepared
            reset_chunk_pool()
    return [concat_datasets(parts) for parts in block_parts]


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
        return load_table(path)
    dataset_settings = get_dataset_settings().long_window(window_seconds)
    spec = LongTableSpec(injection_seed, long_window, wide)
    parts = {
        # a read error stops long_table, as before
        name: (
            stream_long_source(name, window_seconds, [spec])[0]
            if should_stream(name, dataset_settings)
            else long_part(
                name,
                long_source(name),
                window_seconds,
                injection_seed,
                long_window,
                wide,
            )
        )
        for name in sources
    }
    # a source with no clean window to inject into came back as None: left out
    built = {name: part for name, part in parts.items() if part is not None}
    table = join_parts(list(built.values()), list(built))
    save_table(table, path)
    return table


def table_fields(table: WindowDataset) -> dict[str, Any]:
    return {f.name: getattr(table, f.name) for f in dataclasses.fields(table)}


def save_table(table: WindowDataset, path: Path) -> None:
    """Pickle the table by field name; an interrupted write is not cached."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_pickle(table_fields(table), path)


def load_table(path: Path) -> WindowDataset:
    # the file holds the table by field name: written by save_table only
    return WindowDataset(**cast(dict[str, Any], load_pickle(path)))


def parts_folder(table_path: Path) -> Path:
    """Where ensure_long_tables keeps a table's source parts until it writes the
    table: named after the table, so a failed run picks them up again."""
    return cache_root() / "long_parts" / table_path.stem


def save_part(part: WindowDataset | None, path: Path) -> None:
    """A source's part of a table; None when long_part skipped the source."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_pickle(None if part is None else table_fields(part), path)


def load_part(path: Path) -> WindowDataset | None:
    # the file holds a part by field name, or None: written by save_part only
    fields = load_pickle(path)
    return None if fields is None else WindowDataset(**cast(dict[str, Any], fields))


def build_parts(
    window_seconds: float, missing: list[TablePlan], sources: tuple[str, ...]
) -> None:
    """Every missing table's part of each source on disk, each source read once; a
    source whose parts are all there already is not read."""
    dataset_settings = get_dataset_settings().long_window(window_seconds)
    for name in sources:
        todo = [plan for plan in missing if not (plan.parts / f"{name}.pkl").exists()]
        if not todo:
            continue
        if should_stream(name, dataset_settings):
            parts = stream_long_source(
                name, window_seconds, [plan.spec for plan in todo]
            )
            for plan, part in zip(todo, parts, strict=True):
                save_part(part, plan.parts / f"{name}.pkl")
            continue
        data = long_source(name)  # a read error stops the run, as in long_table
        for plan in todo:
            spec = plan.spec
            part = long_part(
                name, data, window_seconds, spec.seed, spec.long_window, spec.wide
            )
            save_part(part, plan.parts / f"{name}.pkl")


def join_saved_parts(parts: Path, sources: tuple[str, ...]) -> WindowDataset:
    """A table's saved parts joined in ``sources`` order, skipped sources left out."""
    saved = {name: load_part(parts / f"{name}.pkl") for name in sources}
    built = {name: part for name, part in saved.items() if part is not None}
    return join_parts(list(built.values()), list(built))


def ensure_long_tables(
    window_seconds: float,
    specs: tuple[LongTableSpec, ...],
    sources: tuple[str, ...] | None = None,
) -> None:
    """Cache the long table of every spec not cached yet, reading each source once
    for all of them (#169); long_table then loads them. The parts wait on disk, one
    table in memory at a time; after a failure they stay, and the next call goes on
    from them."""
    if sources is None:
        sources = get_research_settings().long_window.long_sources
    # by path: two specs of one table (a seed listed twice, a setup stepped onto
    # itself) build it once, and its parts are not deleted before the second join
    by_path = {
        path: TablePlan(spec, path, parts_folder(path))
        for spec in specs
        if not (
            path := long_table_path(
                window_seconds, spec.seed, sources, spec.long_window, spec.wide
            )
        ).exists()
    }
    plans = list(by_path.values())
    build_parts(window_seconds, plans, sources)
    for plan in plans:
        save_table(join_saved_parts(plan.parts, sources), plan.path)
        shutil.rmtree(plan.parts)  # the table holds them now

"""The short-window model's tables and their cache (#96), moved out of the notebook.

Section 8 of the old notebook, first half: the 20 s window columns and the column
choices, the generator runs, the cached tables, the training and test rows and the
live-sized latency window. The section 10 filters live here too:
``wide_window`` and the cache key read them, and section 8 must run without section
10. ``short_scoring`` fits, reports and tunes on these tables.
"""

import dataclasses
import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import Lock
from typing import cast

import numpy as np

from guardian_layer.ai.datasets.screening import CleanScreen
from guardian_layer.ai.datasets.windows import (
    LabelledWindows,
    Process,
    process_window,
    window_series,
)
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.denoise import kalman as kalman_clean
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import KalmanSettings, PreprocessSettings, get_settings
from guardian_layer.utils.dataset_config import DatasetSettings, get_dataset_settings
from guardian_layer.utils.schema import (
    BoolArray,
    CleanContext,
    FloatArray,
    LabeledReading,
    Sensor,
    SourceReadings,
    WindowDataset,
)
from research.shared.arrays.registry import make_runner
from research.shared.arrays.schema import RunnerInputs
from research.shared.arrays.short_columns import ShortColumns
from research.shared.cache import load_pickle, save_pickle
from research.shared.data import data_key, join_parts, source_readings, train_kinds
from research.shared.exceptions import KindCoverageError, MissingMetadataError
from research.shared.optimization import late_windows
from research.shared.parallel import sized_pool
from research.shared.paths import cache_root, resolve_model_dir
from research.shared.settings import get_research_settings

# the generator moved in #127; mocks.telemetry_generator re-exports only part of it
from mocks.data_generator.telemetry_generator import generate  # isort: skip

CleanHandler = Callable[[FloatArray], FloatArray]


def short_kinds() -> tuple[str, ...]:
    """The kinds visible within 20 s: drift is a long-window kind, inside 20 s it
    looks like normal change (#13, #96)."""
    return tuple(kind for kind in train_kinds() if kind != "drift")


def gap_windows() -> dict[str, int]:
    """Training windows dropped before a grid source's time cut.

    Grid sources are read in block_hours blocks and cut once in time: the training
    windows in the block_hours before a later split are dropped, so no continuous
    stretch of signal lies on both sides; generator runs are independent, no gap.
    """
    settings = get_research_settings()
    injection = get_dataset_settings().injection
    return {
        name: injection.block_hours * 3600 // settings.common.window_seconds
        for name in settings.short_window.short_sources
    }


def short_settings() -> DatasetSettings:
    """20 s windows of time; the generator's period lives here only, not in the
    yaml."""
    dataset_settings = get_dataset_settings()
    injection = dataset_settings.injection
    return dataset_settings.model_copy(
        update={
            "injection": injection.model_copy(
                update={
                    "window_seconds": float(
                        get_research_settings().common.window_seconds
                    ),
                    "sample_seconds": {**injection.sample_seconds, "generator": 1.0},
                }
            )
        }
    )


def short_model_dir() -> Path:
    """Where the short-window model is written; the folder is committed (shipped)."""
    return resolve_model_dir(get_research_settings().short_window.short_model_dir)


def base_keys() -> tuple[str, ...]:
    """What the saved baseline model reads."""
    return PreProcess().feature_keys("none")


def value_keys() -> tuple[str, ...]:
    return tuple(get_settings().preprocess.value_keys)


def counter_keys() -> tuple[str, ...]:
    return tuple(get_settings().preprocess.counter_keys)


# candidate columns: value features of the window z-scored (z_) or robust z-scored
# (rz_), shape features, decoupling at the sensor's own rate (n_); the winner's
# (results.md 4.2) are PreProcess's short-window keys, the rest research only
def z_keys() -> tuple[str, ...]:
    return tuple(f"z_{key}" for key in value_keys())


def rz_keys() -> tuple[str, ...]:
    return tuple(f"rz_{key}" for key in value_keys())


def shape_keys() -> tuple[str, ...]:
    return tuple(get_settings().preprocess.shape_keys)


def native_keys() -> tuple[str, ...]:
    methods = get_research_settings().common.methods
    method_keys = get_settings().preprocess.method_keys
    return tuple(f"n_{key}" for method in methods[1:] for key in method_keys[method])


def wide_keys() -> tuple[str, ...]:
    return (*base_keys(), *z_keys(), *rz_keys(), *shape_keys(), *native_keys())


def short_model_keys() -> tuple[str, ...]:
    """What the saved short-window model reads: the counters and PreProcess's
    short-window keys (robust z + shape + native_method at the sensor's own rate)."""
    return (*counter_keys(), *PreProcess().short_keys())


def rate_sources() -> dict[float, str]:
    """Readings per second -> the real source that picks its threshold (the generator
    picks none: its windows are the easy, near-repeated ones). The YAML keys are
    strings; the model's rate thresholds are keyed by the float rate."""
    return {
        float(rate): source
        for rate, source in get_research_settings().short_window.rate_sources.items()
    }


def tested_kalman() -> KalmanSettings:
    """The pipeline's Kalman (pipelines/denoise.py) with the setup section 10 tested:
    forward filter, fixed noise, no jump pass-through, and repeated readings smoothed
    too (the rule that keeps them came later; these tables were built without it)."""
    return KalmanSettings(keep_repeats=False)


def kalman_process_ratio() -> float:
    """The tested Kalman's process ratio: in the table cache key."""
    return tested_kalman().process_ratio


def filterable(values: FloatArray) -> bool:
    """Enough readings to filter, and not flat: otherwise every filter returns a
    copy (a stuck sensor must stay stuck)."""
    return (
        len(values) >= get_settings().preprocess.min_samples
        and float(np.ptp(values)) > 0
    )


def no_filter(values: FloatArray) -> FloatArray:
    return values.copy()


def median_filter(values: FloatArray) -> FloatArray:
    """Centred moving median of clean_window readings; the ends repeat their edge
    value."""
    clean_window = get_research_settings().cleaning.clean_window
    if not filterable(values) or len(values) < clean_window:
        return values.copy()
    padded = np.pad(values, clean_window // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, clean_window)
    return np.median(windows, axis=1)


def ema_filter(values: FloatArray) -> FloatArray:
    """Exponential moving average, forward in time (a first-order low-pass)."""
    ema_alpha = get_research_settings().cleaning.ema_alpha
    if not filterable(values):
        return values.copy()
    out = np.empty_like(values)
    out[0] = values[0]
    for index in range(1, len(values)):
        out[index] = ema_alpha * values[index] + (1 - ema_alpha) * out[index - 1]
    return out


def kalman_filter(values: FloatArray) -> FloatArray:
    """The pipeline's Kalman cleaning with the setup tested here (tested_kalman)."""
    return kalman_clean(
        CleanContext(values, tested_kalman(), get_settings().preprocess.min_samples)
    )


# filter name -> filter: one function per variant and a registry (lead, PR #97)
CLEAN_REGISTRY: dict[str, CleanHandler] = {
    "none": no_filter,
    "median": median_filter,
    "ema": ema_filter,
    "kalman": kalman_filter,
}


def wide_window(
    preprocessor: PreProcess,
    decompose: Decompose,
    method: str,
    window: list[Sensor],
    clean: str | None = None,
) -> dict[str, dict[str, float]]:
    """process_window's rows plus every candidate column (wide_keys) of each sensor:
    the experiments then choose columns instead of rebuilding windows. The candidate
    columns read each sensor's series cleaned by ``preprocessor.clean`` (as
    PreProcess.short_features does live), or, with ``clean``, by that section 10
    filter ("none": the raw series); process_window's rows stay raw."""
    methods = get_research_settings().common.methods
    series = window_series(preprocessor, window)
    rows = process_window(preprocessor, decompose, method, window, series)
    # without a filter the columns read process_window's cleaned series: its short
    # features (shape, native_method's decoupling) are these columns already
    reused = clean is None
    native_method = preprocessor.settings.native_method
    for sensor_id, sensor in series.items():
        times = sensor.times
        # the registry lookup only for a named filter: section 8 runs without 10
        raw = sensor.cleaned if clean is None else CLEAN_REGISTRY[clean](sensor.raw)
        for prefix, scaled in (
            ("z_", preprocessor.normalize(raw, None)),
            ("rz_", preprocessor.robust_z(raw)),
        ):
            features = preprocessor.value_features(times, scaled, False)
            rows[sensor_id] |= {prefix + key: value for key, value in features.items()}
        if not reused:
            rows[sensor_id] |= preprocessor.shape_features(raw)
        for decoupling in methods[1:]:
            if reused and decoupling == native_method:
                continue
            rows[sensor_id] |= preprocessor.native_decoupling(
                decompose, decoupling, times, raw
            )
    return rows


def generator_readings(seed: int, duration: int) -> list[LabeledReading]:
    """A clean generator run (no fault, no packet problem) as loader readings.

    Ids become "generator:<id>:<type>" like every loader's, so each sensor is its own
    station; ranges and locations are kept. The sensor without metadata is left out:
    read needs its packet_order and type.
    """
    telemetry, _ = generate(
        seed=seed,
        sensors=get_research_settings().evaluation.sensors,
        duration=duration,
        anomaly_rate=0.0,
    )
    readings = []
    for message in telemetry:
        meta = message["metadata"]
        if meta is None:
            continue
        sensor_id = f"generator:{message['sensor_id']}:{meta['type']}"
        sensor = Sensor.model_validate(message | {"sensor_id": sensor_id})
        readings.append(LabeledReading(sensor))
    return readings


_generator_lock = Lock()
# the generator runs read in this process, by seed, length and the settings they are
# made and read with: every short table builds the same ones (#169)
_generator_runs: dict[tuple[int, int, str], SourceReadings] = {}


def generator_source(seed: int, duration: int) -> SourceReadings:
    """A clean generator run read for the short windows, made once a process: every
    short table builds the same runs (#169), 2 s each to make. Building never
    changes the readings it is given."""
    sensors = get_research_settings().evaluation.sensors
    settings = short_settings()
    read_with = json.dumps([sensors, settings.model_dump(mode="json")], sort_keys=True)
    key = (seed, duration, read_with)
    with _generator_lock:
        data = _generator_runs.get(key)
    if data is None:
        builder = LabelledWindows(settings, method="none")
        data = builder.read("generator", generator_readings(seed, duration))
        with _generator_lock:
            _generator_runs[key] = data
    return data


def reset_generator_runs() -> None:
    """Forget the generator runs read so far (tests)."""
    with _generator_lock:
        _generator_runs.clear()


def whole_second_window(
    preprocessor: PreProcess,
    decompose: Decompose,
    method: str,
    window: list[Sensor],
    clean: str | None = None,
) -> dict[str, dict[str, float]]:
    """wide_window on timestamps cut to whole seconds, as the Twin sends them (#13):
    the features the model would get live from a 10 readings/s stream."""
    cut = [
        reading.model_copy(
            update={"timestamp": reading.timestamp.replace(microsecond=0)}
        )
        for reading in window
    ]
    return wide_window(preprocessor, decompose, method, cut, clean)


def grid_part(
    name: str,
    data: SourceReadings,
    injection_seed: int,
    whole_second: bool = False,
    clean: str | None = None,
    preprocess: PreprocessSettings | None = None,
) -> WindowDataset:
    """One grid source's 20 s sensor-windows (wide_keys) from its readings ``data``,
    short-window kinds injected: wide_window's, or whole_second_window's; ``clean``:
    a section 10 filter; ``preprocess``: settings other than the defaults (a cleaning
    setup). Built by the short_window table_runner, its window chunks in the chunk
    pool; the copy's readings are trusted."""
    process: Process = whole_second_window if whole_second else wide_window
    if clean is not None:
        process = partial(process, clean=clean)
    runner_name = get_research_settings().short_window.table_runner
    builder = LabelledWindows(
        short_settings(),
        method="none",
        preprocessor=PreProcess("none", settings=preprocess),
        screen=CleanScreen(),
    )
    pool = sized_pool(builder, data, runner_name)
    columns = ShortColumns(
        None if clean is None else CLEAN_REGISTRY[clean],
        whole_second,
        tuple(get_research_settings().common.methods[1:]),
    )
    clean_path = short_clean_path(name, whole_second, clean, preprocess)
    inputs = RunnerInputs(pool, columns, builder, data, wide_keys(), clean_path)
    return builder.build(
        data,
        injection_seed,
        short_kinds(),
        process,
        wide_keys(),
        chunks=pool.chunks,
        run=make_runner(runner_name, inputs).run,
        trusted=True,
    )


def grid_parts(
    name: str,
    injection_seed: int,
    whole_seconds: tuple[bool, ...],
    clean: str | None,
    preprocess: PreprocessSettings | None,
) -> list[WindowDataset]:
    """One grid source's parts, one per whole_second choice, from one read of it
    (#169)."""
    data = source_readings(name)
    return [
        grid_part(name, data, injection_seed, whole, clean, preprocess)
        for whole in whole_seconds
    ]


def generator_part(
    seed: int,
    injection_seed: int,
    process: Process = wide_window,
    preprocess: PreprocessSettings | None = None,
) -> WindowDataset:
    """One clean generator run's 20 s sensor-windows (wide_keys), kinds injected.
    Its window chunks run in the chunk pool; generated readings are not from the
    validated cache, so they keep the per-reading validator."""
    builder = LabelledWindows(
        short_settings(),
        method="none",
        preprocessor=PreProcess("none", settings=preprocess),
    )
    data = generator_source(seed, get_research_settings().generator_duration)
    pool = sized_pool(builder, data)
    return builder.build(
        data,
        injection_seed,
        short_kinds(),
        process,
        wide_keys(),
        chunks=pool.chunks,
        run=pool.run,
    )


def held_out_runs(runs: list[WindowDataset]) -> list[WindowDataset]:
    """The generator's training runs, the last of them validating. Every window of a
    run trains (short_train), so whole runs validate: no run has both."""
    share = get_dataset_settings().injection.validation_share
    first = len(runs) - max(1, round(share * len(runs)))
    return [
        dataclasses.replace(run, late=np.full(len(run.label), number >= first))
        for number, run in enumerate(runs)
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class ShortTables:
    train: WindowDataset  # the grid sources and the generator training runs
    generator: WindowDataset  # the generator runs of seeds: never trained on
    whole_second: WindowDataset  # grid_frequency_100ms, whole-second timestamps


def short_tables(
    injection_seed: int,
    clean: str | None = None,
    preprocess: PreprocessSettings | None = None,
) -> ShortTables:
    """Every table of one injection seed, cleaned by the preprocess settings
    (``preprocess``, else the defaults) or by the section 10 filter ``clean``; the
    parts are built one after another, each split across the chunk pool."""
    settings = get_research_settings()
    short_sources = settings.short_window.short_sources
    generator_train_seeds = settings.short_window.generator_train_seeds
    seeds = settings.evaluation.seeds
    process: Process = wide_window
    if clean is not None:
        process = partial(wide_window, clean=clean)
    runs = (*generator_train_seeds, *seeds)
    # whole_second is built from the same read of grid_frequency_100ms (#169)
    whole_source = short_sources[1]
    grids = [
        grid_parts(
            name,
            injection_seed,
            (False, True) if name == whole_source else (False,),
            clean,
            preprocess,
        )
        for name in short_sources
    ]
    whole_second = grids[1][1]
    generated = [
        generator_part(seed, injection_seed, process, preprocess) for seed in runs
    ]
    trained = len(generator_train_seeds)
    return ShortTables(
        train=join_parts(
            [*(parts[0] for parts in grids), *held_out_runs(generated[:trained])],
            [*short_sources, *(f"generator_{s}" for s in generator_train_seeds)],
        ),
        generator=join_parts(
            generated[trained:], [f"generator_{seed}" for seed in seeds]
        ),
        whole_second=whole_second,
    )


def table_cache_path(
    injection_seed: int,
    clean: str | None = None,
    preprocess: PreprocessSettings | None = None,
) -> Path:
    """Where short_tables of this seed (filter, settings) are cached, keyed by
    everything they read."""
    key = short_key(clean, preprocess)
    return cache_root() / "short_tables" / f"seed{injection_seed}_{key}.pkl"


def short_clean_path(
    name: str,
    whole_second: bool,
    clean: str | None,
    preprocess: PreprocessSettings | None,
) -> Path:
    """Where the seed reuse caches a grid part's fault-free columns: the short
    tables' key, no seed (#169)."""
    part = "whole_second" if whole_second else "wide"
    key = short_key(clean, preprocess)
    return cache_root() / "short_clean_columns" / f"{name}_{part}_{key}.pkl"


def short_key(clean: str | None, preprocess: PreprocessSettings | None) -> str:
    """The short tables' cache key: everything they read but the injection seed."""
    research = get_research_settings()
    settings = get_settings().preprocess if preprocess is None else preprocess
    # a section 10 filter ignores the settings' cleaning: leaving it out keeps the
    # keys of the tables built before #66 added it
    ignored = set() if clean is None else {"clean_method", "kalman"}
    filtered = (
        []
        if clean in (None, "none")
        else [
            [
                clean,
                research.cleaning.clean_window,
                research.cleaning.ema_alpha,
                kalman_process_ratio(),
            ]
        ]
    )
    read = json.dumps(
        [
            research.short_window.cache_version,
            short_settings().injection.model_dump(mode="json"),
            short_settings().screening.model_dump(mode="json"),
            # the grid sources' copy entries and loader settings: a new export or a
            # changed loader changes the tables (#158)
            data_key(research.short_window.short_sources, short_settings()),
            research.short_window.generator_train_seeds,
            research.evaluation.seeds,
            research.generator_duration,
            wide_keys(),
            short_kinds(),
            settings.model_dump(mode="json", exclude=ignored),
            *filtered,
            # only for the array runner: the object tables keep their names
            *(
                ["runner", "arrays"]
                if research.short_window.table_runner == "arrays"
                else []
            ),
        ],
        sort_keys=True,
    )
    return hashlib.sha1(read.encode()).hexdigest()[:12]


def cached_short_tables(
    injection_seed: int,
    clean: str | None = None,
    preprocess: PreprocessSettings | None = None,
) -> ShortTables:
    """short_tables of this seed, from the cache when built with the same settings.
    The key sees a new export and a changed loader setting (#158); bump
    cache_version after changing the build code: it cannot see that."""
    path = table_cache_path(injection_seed, clean, preprocess)
    if path.exists():
        # the file holds the tables by field name: written by this function only
        return ShortTables(**cast(dict[str, WindowDataset], load_pickle(path)))
    tables = short_tables(injection_seed, clean, preprocess)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = {
        field.name: getattr(tables, field.name) for field in dataclasses.fields(tables)
    }
    save_pickle(parts, path)
    return tables


def select(data: WindowDataset, keys: tuple[str, ...]) -> WindowDataset:
    """A wide table with only these columns, in this order."""
    wide = wide_keys()
    columns = [wide.index(key) for key in keys]
    return dataclasses.replace(data, features=data.features[:, columns])


def select_tables(tables: ShortTables, keys: tuple[str, ...]) -> ShortTables:
    return ShortTables(
        **{
            f.name: select(getattr(tables, f.name), keys)
            for f in dataclasses.fields(tables)
        }
    )


def short_usable(data: WindowDataset) -> BoolArray:
    """The rows the model may see: no real fault, no event, no spoof (the static
    check owns spoofed_data)."""
    return ~data.real_fault & ~data.event & (data.kind != "spoof")


def embargo(
    data: WindowDataset,
    before: BoolArray,
    after: BoolArray,
    gaps: dict[str, int] | None = None,
) -> BoolArray:
    """``before`` without its rows less than ``gaps[dataset]`` windows before the
    first ``after`` row of the same dataset (``gaps`` defaults to gap_windows()).

    Window numbers grow with time (the gaps between sampled blocks included), so a
    window difference is a time difference. A dataset without a gap is kept whole,
    and so is one the gap would empty (printed).
    """
    if gaps is None:
        gaps = gap_windows()
    kept = before.copy()
    for name, gap in gaps.items():
        own = data.dataset == name
        if not (after & own).any():
            continue
        first = data.window[after & own].min()
        near = before & own & (data.window >= first - gap)
        if near.sum() == (before & own).sum():
            print(f"{name}: the gap would drop every row before the cut; kept")
            continue
        kept &= ~near
    return kept


def short_train(data: WindowDataset) -> BoolArray:
    """The training rows: a grid source's early windows minus the gap before its
    test windows; every window of a generator run (its runs are tested apart)."""
    usable = short_usable(data)
    train = (data.train | (data.dataset == "generator")) & usable
    return embargo(data, train, ~data.train & usable)


def test_rows(tables: ShortTables) -> dict[str, tuple[WindowDataset, BoolArray]]:
    """Test 1 (each grid source's held-out windows) and test 3 (the generator runs
    of seeds, every window: they never trained)."""
    data = tables.train
    held_out = ~data.train & short_usable(data)
    return {
        **{
            f"Test 1, {s}": (data, held_out & (data.dataset == s))
            for s in get_research_settings().short_window.short_sources
        },
        "Test 3, generator": (tables.generator, short_usable(tables.generator)),
    }


def located(reading: Sensor, copy: int, station: int) -> Sensor:
    """A copy of the reading under a new id, at its own point (about 100 m apart)."""
    if reading.metadata is None:
        raise MissingMetadataError(f"{reading.sensor_id} has no metadata")
    metadata = reading.metadata.model_copy(
        update={"lat": 36.79 + 0.001 * copy, "lon": 10.18 + 0.001 * station}
    )
    return reading.model_copy(
        update={"sensor_id": f"{reading.sensor_id}#{copy}", "metadata": metadata}
    )


def latency_window() -> list[Sensor]:
    """One 20 s window of grid_frequency_100ms readings (200 per sensor), its few
    stations copied under new ids up to twin_sensors sensors: the size of a live
    window. Each copy gets its own location, so the neighbour step runs as live."""
    settings = get_research_settings().short_window
    twin_sensors = settings.twin_sensors
    data = source_readings(settings.short_sources[1])
    builder = LabelledWindows(short_settings(), method="none")
    period = float(data.info.sample_seconds)
    window = data.readings.slot // builder.slots_per_window(period)
    rows = np.flatnonzero(window == np.bincount(window).argmax())  # the fullest one
    base_time = datetime.fromtimestamp(float(data.info.start), UTC)
    readings = builder.window_sensors(
        data, rows, data.readings.value, base_time, period
    )
    stations = sorted({reading.sensor_id for reading in readings})
    copies = [
        located(reading, copy, stations.index(reading.sensor_id))
        for copy in range(-(-twin_sensors // len(stations)))
        for reading in readings
    ]
    kept = set(sorted({reading.sensor_id for reading in copies})[:twin_sensors])
    return [reading for reading in copies if reading.sensor_id in kept]


def require_kinds(data: WindowDataset, rows: dict[str, BoolArray]) -> None:
    """Every kind the model learns is in each named row set of every source that has
    rows there: a time cut never leaves one side without a kind."""
    wanted = set(short_kinds()) - {"spoof"}
    for part, chosen in rows.items():
        for source in np.unique(data.dataset):
            own = chosen & (data.dataset == source)
            missing = wanted - set(np.unique(data.kind[own]).tolist())
            if own.any() and missing:
                raise KindCoverageError(f"{source} {part}: no {missing}")


def split_counts(data: WindowDataset, train: BoolArray) -> dict[str, dict[str, int]]:
    """Per source, the sensor-windows that train, validate, test, or the gap drops."""
    usable = short_usable(data)
    late = late_windows(data, train)
    fitted = embargo(data, train & ~late, late)
    held_out = ~data.train & usable & (data.dataset != "generator")
    dropped = (data.train | (data.dataset == "generator")) & usable & ~fitted & ~late
    return {
        str(source): {
            "training": int((fitted & own).sum()),
            "validation": int((late & own).sum()),
            "test": int((held_out & own).sum()),
            "dropped by the gap": int((dropped & own).sum()),
        }
        for source in np.unique(data.dataset)
        for own in [data.dataset == source]
    }


def normalizations() -> dict[str, tuple[str, ...]]:
    """Column choices of the generalization experiments (research only: the saved
    model keeps PreProcess's features)."""
    keys = base_keys()
    source_keys = get_research_settings().optimization.source_keys
    return {
        "base": keys,
        "base, no source columns": tuple(key for key in keys if key not in source_keys),
        "z-score": (
            *counter_keys(),
            *(
                key
                for key in z_keys()
                if key not in ("z_sample_count", "z_has_range", "z_mean")
            ),
        ),
        "robust z": (
            *counter_keys(),
            *(
                key
                for key in rz_keys()
                if key not in ("rz_sample_count", "rz_has_range", "rz_mean")
            ),
        ),
    }


def decoupling_groups() -> dict[str, tuple[str, ...]]:
    """Each decoupling method's columns at the sensor's own rate."""
    method_keys = get_settings().preprocess.method_keys
    return {
        method: tuple(f"n_{key}" for key in method_keys[method])
        for method in get_research_settings().common.methods[1:]
    }

"""The short-window model's tables and scoring, moved out of the notebook (#134)."""

import dataclasses
import json
import math
from collections.abc import Callable

import numpy as np
import pytest

from guardian_layer.ai.datasets.parquet.exceptions import ParquetManifestMissing
from guardian_layer.ai.datasets.parquet.manifest import read_manifest
from guardian_layer.ai.datasets.parquet.reader import parquet_root
from guardian_layer.ai.datasets.windows import LabelledWindows, process_window
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import Sensor, WindowDataset
from research.shared import short_window
from research.shared.data import join_parts, train_kinds
from research.shared.paths import research_root
from research.shared.settings import get_research_settings
from research.shared.short_scoring import keeps, short_fit
from research.shared.short_window import (
    base_keys,
    counter_keys,
    decoupling_groups,
    embargo,
    gap_windows,
    generator_part,
    generator_readings,
    kalman_process_ratio,
    native_keys,
    normalizations,
    rate_sources,
    rz_keys,
    select,
    shape_keys,
    short_kinds,
    short_model_keys,
    short_settings,
    short_train,
    short_usable,
    table_cache_path,
    value_keys,
    whole_second_window,
    wide_keys,
    wide_window,
    z_keys,
)

baseline = json.loads(
    (research_root() / "tests/research/fixtures/baseline_134.json").read_text(
        encoding="utf-8"
    )
)
constants = baseline["constants"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SHORT_KINDS", short_kinds),
        ("GAP_WINDOWS", gap_windows),
        ("BASE_KEYS", base_keys),
        ("VALUE_KEYS", value_keys),
        ("COUNTER_KEYS", counter_keys),
        ("SHAPE_KEYS", shape_keys),
        ("Z_KEYS", z_keys),
        ("RZ_KEYS", rz_keys),
        ("NATIVE_KEYS", native_keys),
        ("WIDE_KEYS", wide_keys),
        ("SHORT_MODEL_KEYS", short_model_keys),
        ("KALMAN_PROCESS_RATIO", kalman_process_ratio),
        ("NORMALIZATIONS", normalizations),
        ("DECOUPLING_GROUPS", decoupling_groups),
        ("RATE_SOURCES", rate_sources),
    ],
)
def test_derived_names_match_snapshot(
    name: str,
    value: Callable[[], object],
    assert_same_ordered: Callable[[object, object], None],
) -> None:
    assert_same_ordered(value(), constants[name])


def test_rate_sources_are_keyed_by_float_rate() -> None:
    assert rate_sources() == {1.0: "grid_frequency", 10.0: "grid_frequency_100ms"}


@pytest.mark.parametrize("pair", sorted(baseline["short_cache_names"]))
def test_short_cache_names_match_snapshot(pair: str) -> None:
    clean, seed = pair.split("|")
    name = table_cache_path(int(seed), None if clean == "None" else clean).name
    assert name == baseline["short_cache_names"][pair]


def test_table_cache_key_changes_with_what_the_build_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = table_cache_path(0)
    kinds = short_kinds()
    monkeypatch.setattr(
        short_window, "short_kinds", lambda: kinds[:-1]
    )  # lambda: a one-test stand-in
    assert table_cache_path(0) != path
    # not undo(): it would also drop the conftest's fixed data key
    monkeypatch.setattr(short_window, "short_kinds", short_kinds)
    other = get_settings().preprocess.model_copy(update={"rolling_samples": 6})
    assert table_cache_path(0, preprocess=other) != path
    assert table_cache_path(0) == path


def test_generator_readings_windows_and_wide_columns() -> None:
    settings = get_research_settings()
    window_seconds = settings.common.window_seconds
    generator_seeds = settings.short_window.generator_train_seeds
    assert not set(generator_seeds) & set(settings.evaluation.seeds), "overlap"
    readings = generator_readings(0, 60)
    assert all(r.sensor.metadata is not None for r in readings)
    # the sensor without metadata is left out
    assert (
        len({r.sensor.sensor_id for r in readings}) == settings.evaluation.sensors - 1
    )
    assert all(r.sensor.sensor_id.startswith("generator:") for r in readings)
    builder = LabelledWindows(short_settings(), method="none")
    data = builder.read("generator", generator_readings(0, 600))
    assert builder.window_groups(data, 1).window_slots == 20
    assert "drift" not in short_kinds() and set(short_kinds()) < set(train_kinds())
    window = [r.sensor for r in generator_readings(0, window_seconds)]
    base = process_window(PreProcess(), Decompose(), "none", window)
    # 1 s data has whole-second timestamps already: cutting must change nothing
    cut = whole_second_window(PreProcess(), Decompose(), "none", window)
    assert cut == wide_window(PreProcess(), Decompose(), "none", window)

    # the wide table's columns: finite on flat and short windows, base untouched
    preprocessor = PreProcess()
    assert len(preprocessor.native_grid(np.arange(20) * 0.1, np.zeros(20))) == 20
    assert len(preprocessor.native_grid(np.arange(20.0), np.zeros(20))) == 20
    assert np.isfinite(preprocessor.robust_z(np.array([1.0, 1.0, 1.0, 5.0]))).all()
    for values in (np.zeros(20), np.array([1.0, 2.0]), np.arange(20.0)):
        assert np.isfinite(list(preprocessor.shape_features(values).values())).all()
    wide = wide_window(PreProcess(), Decompose(), "none", window)
    assert all(set(wide[s]) == set(wide_keys()) for s in wide)
    assert all(wide[s][k] == base[s][k] for s in base for k in base[s])
    assert all(np.isfinite(list(wide[s].values())).all() for s in wide)


def copy_holds(source: str) -> bool:
    """Whether the Parquet copy at datasets.root holds the source."""
    try:
        manifest = read_manifest(parquet_root(get_dataset_settings()))
    except ParquetManifestMissing:
        return False
    return source in manifest.sources


@pytest.mark.skipif(
    not copy_holds("grid_frequency_100ms"),
    reason="needs grid_frequency_100ms in the Parquet copy",
)
def test_latency_window_has_located_twin_sensors() -> None:
    rows = process_window(
        PreProcess(), Decompose(), "none", short_window.latency_window()
    )
    assert len(rows) == get_research_settings().short_window.twin_sensors
    # located sensors get their k nearest; without locations the whole cluster (41)
    k = get_settings().preprocess.neighbors
    assert all(row["neighbor_count"] == k for row in rows.values())


@pytest.fixture(scope="module")
def two_runs() -> tuple[WindowDataset, WindowDataset]:
    """Two generator runs' base columns (180 windows each, the first 126 train)."""
    keys = base_keys()
    return select(generator_part(100, 0), keys), select(generator_part(101, 0), keys)


def named(data: WindowDataset, name: str) -> WindowDataset:
    """The rows as if they came from the source ``name``."""
    return dataclasses.replace(data, dataset=np.full(len(data.kind), name))


def test_embargo_and_short_fit_thresholds(
    two_runs: tuple[WindowDataset, WindowDataset],
) -> None:
    part, other = two_runs
    source = get_research_settings().short_window.short_sources[0]
    live_source = get_research_settings().live_source
    grid = named(part, source)
    after = ~grid.train
    first = int(grid.window[after].min())
    kept = embargo(grid, grid.train, after, {source: 10})
    assert not (kept & (grid.window >= first - 10)).any()  # the 10 windows before go
    assert (kept == (grid.train & (grid.window < first - 10))).all()  # the rest stay
    assert (embargo(grid, grid.train, after, {}) == grid.train).all()  # no gap set
    # a gap longer than the training windows would empty the source: kept whole
    assert (embargo(grid, grid.train, after, {source: 1000}) == grid.train).all()
    assert not (short_usable(part) & (part.kind == "spoof")).any()
    # a generator run trains on all its windows, a grid source on its early ones only
    assert short_train(part).sum() == short_usable(part).sum()
    assert not (short_train(grid) & ~grid.train).any()

    # a threshold per source and a pooled one; the model keeps the live source's
    # threshold when it trained on it, else the pooled one
    two = join_parts([part, other], ["generator_100", "generator_101"])
    model, thresholds, _ = short_fit(two, short_train(two))
    assert set(thresholds) == {"pooled", "generator"}
    assert model.threshold == thresholds["pooled"]
    live = named(two, live_source)
    model, thresholds, _ = short_fit(live, live.train & short_usable(live))
    assert set(thresholds) == {"pooled", live_source}
    assert model.threshold == thresholds[live_source]


def test_saved_model_gets_a_threshold_per_sampling_rate(
    two_runs: tuple[WindowDataset, WindowDataset],
) -> None:
    sources = get_research_settings().short_window.short_sources
    grids = join_parts(
        [named(part, name) for part, name in zip(two_runs, sources, strict=True)],
        list(sources),
    )
    model, thresholds, _ = short_fit(grids, short_train(grids))
    assert model.threshold_for(20) == thresholds[sources[0]]  # 1 reading/s
    assert model.threshold_for(200) == thresholds[sources[1]]  # 10 readings/s
    assert model.threshold == thresholds[get_research_settings().live_source]


def test_keep_rule() -> None:
    reference = {"unseen_mean": 0.2, "val_pr_auc_a": 0.80}
    assert keeps({"unseen_mean": 0.3, "val_pr_auc_a": 0.79}, reference)
    assert not keeps({"unseen_mean": 0.3, "val_pr_auc_a": 0.77}, reference)
    assert not keeps({"unseen_mean": 0.2, "val_pr_auc_a": 0.80}, reference)
    # the generator's own in-source score does not count (synthetic, near-repeated)
    with_generator = reference | {"val_pr_auc_generator": 0.99}
    assert keeps(
        {"unseen_mean": 0.3, "val_pr_auc_a": 0.80, "val_pr_auc_generator": 0.5},
        with_generator,
    )


def test_variant_columns_exist_once_in_the_wide_table() -> None:
    choices, groups = normalizations(), decoupling_groups()
    for keys in (*choices.values(), *groups.values(), shape_keys()):
        assert set(keys) <= set(wide_keys()) and len(set(keys)) == len(keys)
    source_keys = get_research_settings().optimization.source_keys
    assert not set(source_keys) & set(choices["base, no source columns"])
    native_method = get_settings().preprocess.native_method
    assert short_model_keys() == (
        *choices["robust z"],
        *shape_keys(),
        *groups[native_method],
    )


def unranged(reading: Sensor) -> Sensor:
    """The reading without its range."""
    assert reading.metadata is not None  # generator readings carry metadata
    metadata = reading.metadata.model_copy(
        update={"lower_range": None, "upper_range": None}
    )
    return reading.model_copy(update={"metadata": metadata})


def pin_windows() -> list[list[Sensor]]:
    """Three generator windows of three sensors (two water levels, one temperature):
    plain, with duplicate packets, and with the ranges stripped from water_level-01
    (it borrows water_level-02's, a cluster peer) and from temperature-01 (alone in
    its cluster: no range at all)."""
    kept = {
        "generator:water_level-01:water_level",
        "generator:water_level-02:water_level",
        "generator:temperature-01:temperature",
    }
    stripped = {
        "generator:water_level-01:water_level",
        "generator:temperature-01:temperature",
    }
    plain, doubled, no_range = (
        [r.sensor for r in generator_readings(seed, 20) if r.sensor.sensor_id in kept]
        for seed in (0, 1, 2)
    )
    doubled += doubled[:5]  # the same packets again
    no_range = [unranged(r) if r.sensor_id in stripped else r for r in no_range]
    return [plain, doubled, no_range]


def pin_rows(clean: str | None) -> list[dict[str, list[list[str | float]]]]:
    """wide_window on the pin windows, each sensor's row as ordered key/value pairs."""
    return [
        {
            sensor_id: [[key, value] for key, value in row.items()]
            for sensor_id, row in wide_window(
                PreProcess("none"), Decompose(), "none", window, clean
            ).items()
        }
        for window in pin_windows()
    ]


def same_value(left: object, right: object) -> bool:
    if isinstance(left, float) and math.isnan(left):
        return isinstance(right, float) and math.isnan(right)
    # the pin was written on Windows; Linux numpy/LAPACK differ in the last bits,
    # so floats match to 1e-9 here (bit-for-bit equality is proven on real tables
    # by test_speedup_equivalence, on one machine)
    if isinstance(left, float) and isinstance(right, float):
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)
    return left == right


@pytest.mark.parametrize("clean", [None, "none", "kalman"])
def test_wide_window_unchanged(clean: str | None) -> None:
    pinned = json.loads(
        (research_root() / "tests/research/fixtures/wide_window_pin.json").read_text(
            encoding="utf-8"
        )
    )[str(clean)]
    # the pin covers a sensor without any range: the case must not silently go
    assert any(
        dict(pairs)["has_range"] == 0 for window in pinned for pairs in window.values()
    )
    rows = pin_rows(clean)
    assert len(rows) == len(pinned)
    for got, want in zip(rows, pinned, strict=True):
        assert list(got) == list(want)
        for sensor_id, pairs in want.items():
            assert [key for key, _ in got[sensor_id]] == [key for key, _ in pairs]
            differ = [
                (key, value, expected)
                for (key, value), (_, expected) in zip(
                    got[sensor_id], pairs, strict=True
                )
                if not same_value(value, expected)
            ]
            assert not differ, (sensor_id, differ)


def other_data_key(names: tuple[str, ...], settings: object) -> dict[str, str]:
    """A data_key stand-in for a new export of every source."""
    return {name: "exported again" for name in names}


def test_table_cache_key_follows_the_data(monkeypatch: pytest.MonkeyPatch) -> None:
    # a new export or a changed loader setting names another table (#158)
    path = table_cache_path(0)
    monkeypatch.setattr(short_window, "data_key", other_data_key)
    assert table_cache_path(0) != path

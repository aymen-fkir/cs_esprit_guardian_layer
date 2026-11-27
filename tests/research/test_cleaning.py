"""Noise cleaning and the Kalman tuning of both models, moved out of the notebook
(#134)."""

import json
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pytest

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import KalmanSettings, LongWindowSettings, get_settings
from research.shared import cleaning, short_window
from research.shared.cleaning import (
    clean_rows,
    extend_grid,
    jump_step,
    kalman_preprocess,
    keeps_cleaning,
    model_kinds,
    pick_filter,
    pick_setup,
    ratio_step,
    score_tables,
    threshold_for_alarms,
    tuned_kalman,
)
from research.shared.evaluation import Metrics
from research.shared.long_cleaning import (
    long_settings,
    long_setups,
    strength_of,
    with_strength,
)
from research.shared.long_window import long_table_path
from research.shared.optimization import Runs
from research.shared.paths import research_root
from research.shared.settings import get_research_settings
from research.shared.short_window import (
    CLEAN_REGISTRY,
    ShortTables,
    base_keys,
    generator_readings,
    kalman_filter,
    short_model_keys,
    table_cache_path,
    wide_window,
)

baseline = json.loads(
    (research_root() / "tests/research/fixtures/baseline_134.json").read_text(
        encoding="utf-8"
    )
)
constants = baseline["constants"]


@pytest.mark.parametrize(
    ("name", "value"),
    [("MODEL_KINDS", model_kinds), ("CLEAN_ROWS", clean_rows)],
)
def test_derived_names_match_snapshot(
    name: str,
    value: Callable[[], object],
    assert_same_ordered: Callable[[object, object], None],
) -> None:
    assert_same_ordered(value(), constants[name])


def test_filters_keep_length_and_smooth_a_noisy_series() -> None:
    # every filter keeps the length, leaves short and flat series unchanged, and
    # smooths a noisy one; kalman skips a zero noise estimate
    noisy = 50.0 + 0.01 * np.random.default_rng(0).standard_normal(200)
    for name, handler in CLEAN_REGISTRY.items():
        out = handler(noisy)
        assert len(out) == len(noisy) and np.isfinite(out).all() and out is not noisy
        assert name == "none" or np.diff(out).std() < np.diff(noisy).std(), name
        for same in (np.full(20, 0.3), np.arange(3.0)):
            assert np.array_equal(handler(same), same), name
    assert list(CLEAN_REGISTRY) == ["none", "median", "ema", "kalman"]
    # the tuned row is the pipeline's own default cleaning, on the default tables
    tuned_row = get_research_settings().cleaning.tuned_row
    assert list(clean_rows()) == [*CLEAN_REGISTRY, tuned_row]
    assert clean_rows()[tuned_row] is None
    assert np.array_equal(tuned_kalman(noisy), PreProcess().clean(noisy))
    assert np.array_equal(CLEAN_REGISTRY["none"](noisy), noisy)
    steps = np.array([1.0, 1, 1, 1, 2, 2, 2, 2])  # median |step| is 0
    assert np.array_equal(kalman_filter(steps), steps)


def test_a_filter_changes_only_the_candidate_columns_and_its_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # seconds: "none" gives the raw series, a filter changes only the candidate
    # columns, and each filter has its own cache key
    window_seconds = get_research_settings().common.window_seconds
    window = [r.sensor for r in generator_readings(0, window_seconds)]
    plain = wide_window(PreProcess(), Decompose(), "none", window, "none")
    cleaned = wide_window(PreProcess(), Decompose(), "none", window, "median")
    assert all(cleaned[s][k] == plain[s][k] for s in plain for k in base_keys())
    assert any(cleaned[s][k] != plain[s][k] for s in plain for k in short_model_keys())
    assert all(np.isfinite(list(cleaned[s].values())).all() for s in cleaned)
    keys = {name: table_cache_path(0, name) for name in CLEAN_REGISTRY}
    assert len(set(keys.values())) == 4
    settings = get_research_settings()
    other = settings.model_copy(
        update={"cleaning": settings.cleaning.model_copy(update={"ema_alpha": 0.5})}
    )
    # lambda: a one-test stand-in for the settings getter
    monkeypatch.setattr(short_window, "get_research_settings", lambda: other)
    assert table_cache_path(0, "ema") != keys["ema"]
    assert table_cache_path(0, "none") == keys["none"]


def test_trained_tables_read_the_live_cleaning_and_keep_section_10_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # seconds: the tables the model trains on read the cleaning live inference
    # applies, and section 10's tables keep their cache keys when the default changes
    preprocess = get_settings().preprocess
    kalman_settings = preprocess.model_copy(update={"clean_method": "kalman"})
    window_seconds = get_research_settings().common.window_seconds
    window = [r.sensor for r in generator_readings(0, window_seconds)]
    cleaning_pre = PreProcess("none", settings=kalman_settings)
    trained = wide_window(cleaning_pre, Decompose(), "none", window)
    live = process_window(cleaning_pre, Decompose(), "none", window)
    keys = short_model_keys()
    assert all(trained[s][k] == live[s][k] for s in live for k in keys)
    raw = wide_window(cleaning_pre, Decompose(), "none", window, "none")
    assert any(raw[s][k] != trained[s][k] for s in live for k in keys)
    # the cached section 10 tables (built before #66 added the cleaning settings);
    # update this name, and rebuild, only when a preprocess or dataset setting
    # really changes
    assert table_cache_path(0, "none").name == "seed0_99571e186d60.pkl"  # #158 data key
    names = {name: table_cache_path(0, name) for name in CLEAN_REGISTRY}
    default = table_cache_path(0)
    # another default (no cleaning: the shipped one is kalman) names another table
    other = preprocess.model_copy(update={"clean_method": "none"})
    settings = get_settings().model_copy(update={"preprocess": other})
    # lambda: a one-test stand-in for the settings getter
    monkeypatch.setattr(short_window, "get_settings", lambda: settings)
    assert {name: table_cache_path(0, name) for name in CLEAN_REGISTRY} == names
    assert table_cache_path(0) != default
    assert table_cache_path(0, preprocess=other) == table_cache_path(0)


def three_seeds(fa: float, noise: float, noise_sd: float = 0.0) -> list[Metrics]:
    """Three seeds' metrics: false alarms fa (sd 0), noise recall with sample sd
    noise_sd, every other kind 0.9."""
    return [
        {"false_alarms": fa}
        | {f"recall_{k}": 0.9 for k in model_kinds()}
        | {"recall_noise": noise + d}
        for d in (-noise_sd, 0.0, noise_sd)
    ]


def both_sources(rows: dict[str, list[Metrics]]) -> Runs:
    """The same rows for both grid sources' test 1."""
    sources = get_research_settings().short_window.short_sources
    return {f"Test 1, {source}": rows for source in sources}


def test_keep_rule_tolerances_floors_and_pick() -> None:
    none = three_seeds(0.004, 0.80)
    assert not keeps_cleaning(
        both_sources({"none": none, "x": three_seeds(0.004, 0.80)}), "x"
    )
    assert keeps_cleaning(
        both_sources({"none": none, "x": three_seeds(0.002, 0.80)}), "x"
    )
    # a drop within the 0.001 floor is seed noise
    assert not keeps_cleaning(
        both_sources({"none": none, "x": three_seeds(0.0035, 0.80)}), "x"
    )
    assert not keeps_cleaning(
        both_sources({"none": none, "x": three_seeds(0.002, 0.78)}), "x"
    )
    assert keeps_cleaning(
        both_sources({"none": none, "x": three_seeds(0.002, 0.795)}), "x"
    )
    # within one of none's seed sds (0.02) on noise recall
    wide = {"none": three_seeds(0.004, 0.80, 0.02), "x": three_seeds(0.002, 0.785)}
    assert keeps_cleaning(both_sources(wide), "x")
    # one grid source failing is enough
    sources = get_research_settings().short_window.short_sources
    mixed = {
        f"Test 1, {sources[0]}": {"none": none, "x": three_seeds(0.002, 0.80)},
        f"Test 1, {sources[1]}": {"none": none, "x": three_seeds(0.004, 0.80)},
    }
    assert not keeps_cleaning(mixed, "x")
    latency = {name: {"p50_ms": 1.0, "p99_ms": 1.0} for name in CLEAN_REGISTRY}
    every = {
        "none": none,
        "median": three_seeds(0.002, 0.80),
        "ema": three_seeds(0.001, 0.80),
    }
    every["kalman"] = none
    assert pick_filter(both_sources(every), latency) == "ema"
    every["ema"] = every["median"]  # a tie: the faster filter
    slower = latency | {"median": {"p50_ms": 2.0}}
    assert pick_filter(both_sources(every), slower) == "ema"
    assert (
        pick_filter(both_sources(dict.fromkeys(CLEAN_REGISTRY, none)), latency) is None
    )


def test_threshold_flags_at_most_a_share_of_the_normal_windows() -> None:
    normal = np.arange(1, 10) / 10  # 0.1 ... 0.9
    assert (normal > threshold_for_alarms(normal, 0.25)).sum() == 2  # 2 of 9 allowed
    assert (normal > threshold_for_alarms(normal, 0.0)).sum() == 0
    assert (normal > threshold_for_alarms(normal, 1.0)).sum() == 9
    tied = np.array([0.5, 0.5, 0.5, 0.2])
    assert (tied > threshold_for_alarms(tied, 0.5)).sum() <= 2  # ties never exceed it


def scored_runs(unseen: float, alarm: float) -> list[Metrics]:
    return [{"unseen_mean": unseen, "alarms_grid_frequency": alarm}]


def test_kalman_pick_grid_edges_and_settings_copy() -> None:
    plain, smoother = KalmanSettings(), KalmanSettings(mode="smoother")
    runs = {
        "loud": (
            smoother.model_copy(update={"process_ratio": 0.3}),
            scored_runs(0.9, 0.05),
        ),
        "smoother": (smoother, scored_runs(0.704, 0.01)),
        "filter": (plain, scored_runs(0.700, 0.01)),
    }
    assert pick_setup(runs) == "loud"  # no false-alarm gate: the best unseen wins
    tie = {
        "smoother": (smoother, scored_runs(0.7, 0.01)),
        "filter": (plain, scored_runs(0.7, 0.02)),
    }
    assert pick_setup(tie) == "filter"  # an exact tie: the simpler one
    ratios = (0.03, 0.1, 0.3, 1.0)
    assert extend_grid(ratios, list(ratios), 0.1, ratio_step) is None  # interior
    assert extend_grid(ratios, list(ratios), 0.03, ratio_step) == 0.01
    assert extend_grid(ratios, [*ratios, 0.01, 0.01 / 3], 0.01 / 3, ratio_step) is None
    assert extend_grid(ratios, [*ratios, 3.0], 3.0, ratio_step, limit=1) is None
    assert extend_grid(ratios, list(ratios), 1.0, ratio_step, limit=1) == 3.0
    assert extend_grid((2.0, 3.0, 4.0), [2.0, 3.0, 4.0, 1.0], 1.0, jump_step) is None
    tuned = kalman_preprocess(smoother)
    assert tuned.clean_method == "kalman" and tuned.kalman == smoother
    excluded = {"clean_method", "kalman"}
    preprocess = get_settings().preprocess
    assert tuned.model_dump(exclude=excluded) == preprocess.model_dump(exclude=excluded)


class RecordedError(Exception):
    """Carries the arguments score_variant got; raised before any fit runs."""


def recording_score_variant(
    wide: ShortTables, keys: tuple[str, ...], params: dict[str, Any] | None
) -> Metrics:
    raise RecordedError(keys, params)


def test_score_tables_defaults_to_the_shipped_columns_and_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # old score_tables callers keep the shipped columns and settings
    monkeypatch.setattr(cleaning, "score_variant", recording_score_variant)
    empty = ShortTables(*([None] * 3))  # type: ignore[arg-type]
    with pytest.raises(RecordedError) as recorded:
        score_tables(empty)
    assert recorded.value.args == (short_model_keys(), None)


def test_long_settings_their_cache_keys_and_the_setups_around_a_pick() -> None:
    window = get_research_settings().cleaning.long_tune_window
    sources = get_research_settings().long_window.long_sources
    path = partial(long_table_path, window, 0, sources)
    assert long_table_path(window, 0, sources) == path(get_settings().long_window)
    assert long_settings(None).clean_method == "none"
    long = long_settings(KalmanSettings())
    assert long.clean_method == "kalman" and path(long) != path(long_settings(None))
    # the retrain reads the pick back from settings.yaml: a validated copy must name
    # the same cached table
    assert path(LongWindowSettings.model_validate(long.model_dump())) == path(long)
    fixed = long_setups(KalmanSettings(mode="smoother", process_ratio=0.3))
    assert [s.process_ratio for s in fixed[:3]] == [0.3, 0.1, 0.9]
    assert fixed[3].mode == "filter" and fixed[3].process_ratio == 0.3
    estimated = long_setups(KalmanSettings(noise="estimated"))
    assert [s.process_scale for s in estimated[:3]] == [1.0, 0.5, 2.0]
    assert estimated[3].mode == "smoother" and estimated[3].noise == "estimated"
    assert strength_of(with_strength(fixed[0], 0.05)) == 0.05

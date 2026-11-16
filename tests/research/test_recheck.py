"""The re-check after cleaning (#128), moved out of the notebook (#134)."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from research.shared import recheck
from research.shared.evaluation import Metrics
from research.shared.long_window import long_keys, wide_long_columns
from research.shared.paths import cache_root, research_root
from research.shared.recheck import (
    align_long_runs,
    as_z_score,
    current_short,
    decoupling_variants,
    incumbent_long,
    load_pick,
    long_decoupling_variants,
    long_haar,
    long_keeps,
    long_native,
    picks_path,
    recheck_keeps,
    recheck_pick,
    save_pick,
    shape_variants,
    without_decoupling,
)
from research.shared.settings import get_research_settings
from research.shared.short_scoring import small_pick, tuning_name
from research.shared.short_window import (
    decoupling_groups,
    native_keys,
    shape_keys,
    short_model_keys,
    wide_keys,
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
        ("CURRENT_SHORT", current_short),
        ("LONG_HAAR", long_haar),
        ("LONG_NATIVE", long_native),
        ("INCUMBENT_LONG", incumbent_long),
    ],
)
def test_derived_names_match_snapshot(
    name: str,
    value: Callable[[], tuple[str, ...]],
    assert_same_ordered: Callable[[object, object], None],
) -> None:
    assert_same_ordered(value(), constants[name])


def test_picks_live_under_the_cache_root() -> None:
    assert picks_path() == cache_root() / "recheck_128_picks.json"


@pytest.fixture
def tmp_picks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A picks file in a temporary folder: the real one is never written."""
    path = tmp_path / "recheck_128_picks.json"
    # lambda: a one-test stand-in for the path getter
    monkeypatch.setattr(recheck, "picks_path", lambda: path)
    return path


def unseen_runs(unseen: list[float], val: float = 0.9) -> list[Metrics]:
    return [{"unseen_mean": u, "val_pr_auc_grid_frequency": val} for u in unseen]


def test_recheck_keep_rule_and_columns(tmp_picks: Path) -> None:
    # +0.01 is within the seed sd
    assert not recheck_keeps(
        unseen_runs([0.58, 0.60, 0.62]), unseen_runs([0.57, 0.59, 0.61])
    )
    assert recheck_keeps(
        unseen_runs([0.65, 0.66, 0.67]), unseen_runs([0.57, 0.58, 0.59])
    )  # +0.08
    # a clear rise, but one source's in-source PR-AUC drops 0.05
    assert not recheck_keeps(
        unseen_runs([0.65, 0.66, 0.67], 0.85), unseen_runs([0.57, 0.58, 0.59])
    )
    runs = {"a": unseen_runs([0.5] * 3), "b": unseen_runs([0.6] * 3)}
    assert recheck_pick(runs, "a", ("b",)) == "b"
    current = current_short()
    assert set(current) <= set(wide_keys()) and len(current) == len(short_model_keys())
    assert without_decoupling(current) == without_decoupling(short_model_keys())
    assert current[-4:] == decoupling_groups()["haar"]  # the reference stays haar
    assert not set(without_decoupling(current)) & set(native_keys())
    assert load_pick("no such step", current) == current


def test_a_saved_pick_is_read_back(tmp_picks: Path) -> None:
    save_pick("decoupling", ("a", "b"))
    save_pick("shape", ("a",))
    assert load_pick("decoupling", ()) == ("a", "b")
    assert load_pick("shape", ()) == ("a",)
    assert json.loads(tmp_picks.read_text()) == {
        "decoupling": ["a", "b"],
        "shape": ["a"],
    }


def test_the_haar_variant_is_the_shipped_columns() -> None:
    variants = decoupling_variants(current_short())
    assert variants["haar"]["keys"] == current_short()
    assert set(variants) == {"none", *decoupling_groups()}


def test_shape_variants() -> None:
    variants = shape_variants(current_short())
    assert len(variants) == 2 + len(shape_keys())  # current, no shape, minus each key
    assert variants["current"]["keys"] == current_short()
    assert not set(variants["no shape"]["keys"]) & set(shape_keys())
    assert "max_abs_step" not in variants["minus max_abs_step"]["keys"]


def test_robust_z_columns_become_z_score_ones() -> None:
    assert as_z_score(("duplicate_count", "rz_variance", "max_abs_step")) == (
        "duplicate_count",
        "z_variance",
        "max_abs_step",
    )
    assert set(as_z_score(current_short())) <= set(wide_keys())


def long_runs(unseen: list[float], pr: float = 0.95, fa: float = 0.01) -> list[Metrics]:
    return [
        {"unseen_mean": u, "val_pr_auc": pr, "val_false_alarms_per_sensor_day": fa}
        for u in unseen
    ]


def test_long_keep_rule_and_decoupling_variants() -> None:
    old = long_runs([0.82, 0.83, 0.84])
    assert long_keeps(long_runs([0.90, 0.91, 0.92]), old)
    assert not long_keeps(long_runs([0.90, 0.91, 0.92], fa=0.05), old)
    assert not long_keeps(long_runs([0.90, 0.91, 0.92], pr=0.90), old)
    assert not long_keeps(long_runs([0.825, 0.835, 0.845]), old)  # +0.005
    incumbent = incumbent_long()
    assert set(long_haar()) <= set(incumbent) and len(incumbent) == len(long_keys())
    # the native method's columns sit in one block of the long keys
    keys = long_keys()
    at = keys.index(long_native()[0])
    assert keys[at : at + len(long_native())] == long_native()
    assert long_decoupling_variants(incumbent)["haar"] == incumbent
    variants = long_decoupling_variants(incumbent)
    assert set(variants) == {"haar", "none", "fft", "db4", "ssa"}
    for variant in variants.values():
        assert set(variant) <= set(wide_long_columns())
        assert len(set(variant)) == len(variant)


def test_a_source_scored_in_one_seed_only_is_left_out_of_every_mean() -> None:
    aligned = align_long_runs(
        {
            "x": [
                {"unseen_a": 0.8, "unseen_b": 0.2, "unseen_mean": 0.5},
                {"unseen_a": 0.6, "unseen_mean": 0.6},
            ]
        }
    )
    assert aligned == {
        "x": [
            {"unseen_a": 0.8, "unseen_mean": 0.8},
            {"unseen_a": 0.6, "unseen_mean": 0.6},
        ]
    }


def test_small_pick_takes_the_smallest_model_near_the_best() -> None:
    grid = get_research_settings().optimization.tuning_grid
    score = {tuning_name(p): 0.90 for p in grid}
    score[tuning_name(grid[-1])] = 0.903  # 300 trees, depth 8, rate 0.3: the best
    assert small_pick(score) == {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
    }
    score[tuning_name(grid[-1])] = 0.95  # now alone within 0.005 of the best
    assert small_pick(score) == grid[-1]

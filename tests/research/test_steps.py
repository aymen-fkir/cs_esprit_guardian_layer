"""Every research main split into steps, and the tables as DataFrames (#134)."""

import inspect
from types import ModuleType

import numpy as np
import pytest

from research.shared import (
    cleaning,
    data,
    evaluation,
    long_cleaning,
    long_scoring,
    models,
    optimization,
    recheck,
    short_scoring,
)
from research.shared.report import (
    frame_rows,
    markdown_table,
    mean_frame,
    mean_sd,
    mean_sd_frame,
    rows_frame,
)

# rows with cells missing and an extra column: markdown_table reads the first row's
# columns, so the round trip must give back each row's own cells, in row order
ROWS = {
    "b": {"x": "1", "y": "2"},
    "a": {"z": "9", "y": "4", "x": "3"},
    "0.5": {"x": "7", "y": "8"},
}
# markdown_table's output for ROWS before #134 Part 2, copied by hand
TABLE = "| | x | y |\n|---|---|---|\n| b | 1 | 2 |\n| a | 3 | 4 |\n| 0.5 | 7 | 8 |"

# main -> (its module, its steps in the order it calls them)
STEPS: dict[str, tuple[ModuleType, tuple[str, ...]]] = {
    "datasets_main": (data, ("datasets_load", "datasets_build")),
    "evaluate_main": (evaluation, ("evaluate_load", "evaluate_score")),
    "benchmark_main": (
        evaluation,
        ("benchmark_load", "benchmark_build", "benchmark_score"),
    ),
    "compare_main": (models, ("compare_load", "compare_train", "compare_score")),
    "explore_main": (models, ("explore_load", "explore_train", "explore_score")),
    "train_main": (
        models,
        ("train_load", "train_build", "train_train", "train_score"),
    ),
    "optimize_main": (
        optimization,
        ("optimize_load", "optimize_build", "optimize_score"),
    ),
    "clean_main": (cleaning, ("clean_score",)),
    "kalman_main": (cleaning, ("kalman_load", "kalman_score")),
    "long_kalman_main": (long_cleaning, ("long_kalman_load", "long_kalman_score")),
    "long_main": (long_scoring, ("long_window_train", "long_window_score")),
    "short_main": (short_scoring, ("short_window_train", "short_window_score")),
    "generator_main": (short_scoring, ("generator_build", "generator_score")),
    "generalization_main": (short_scoring, ("generalization_score",)),
    "tune_main": (short_scoring, ("tuning_build", "tuning_score")),
    "recheck_decoupling_main": (
        recheck,
        ("recheck_decoupling_build", "recheck_decoupling_score"),
    ),
    "recheck_shape_main": (recheck, ("recheck_shape_build", "recheck_shape_score")),
    "recheck_normalization_main": (
        recheck,
        ("recheck_normalization_build", "recheck_normalization_score"),
    ),
    "recheck_long_features_main": (
        recheck,
        ("recheck_long_features_build", "recheck_long_features_score"),
    ),
    "recheck_long_decoupling_main": (
        recheck,
        ("recheck_long_decoupling_build", "recheck_long_decoupling_score"),
    ),
    "recheck_tuning_main": (
        recheck,
        ("recheck_tuning_load", "recheck_tuning_score"),
    ),
    "recheck_kalman_main": (
        recheck,
        ("recheck_kalman_short_score", "recheck_kalman_long_score"),
    ),
}


def test_markdown_table_unchanged() -> None:
    assert markdown_table(ROWS) == TABLE
    assert markdown_table(frame_rows(rows_frame(ROWS))) == TABLE


def test_frame_rows_gives_back_each_rows_cells() -> None:
    assert frame_rows(rows_frame(ROWS)) == ROWS
    assert list(frame_rows(rows_frame(ROWS))) == list(ROWS)


def test_mean_sd_frame_is_mean_sd_per_row() -> None:
    table = {"b": [{"f1": 1.0}, {"f1": 3.0}], "a": [{"f1": 1.0}]}
    expected = {name: mean_sd(runs) for name, runs in table.items()}
    assert frame_rows(mean_sd_frame(table)) == expected
    assert list(frame_rows(mean_sd_frame(table))) == ["b", "a"]


def test_mean_frame_holds_mean_sd_means_as_numbers() -> None:
    table = {"b": [{"f1": 1.0, "x": 0.5}, {"f1": 3.0, "x": 1.5}], "a": [{"f1": 1.0}]}
    frame = mean_frame(table)
    assert list(frame.index) == ["b", "a"]
    assert frame.loc["b", "f1"] == 2.0
    assert frame.loc["b", "x"] == 1.0
    assert np.isnan(frame.loc["a", "x"])  # a cell the row never had
    for name, runs in table.items():
        for key, cell in mean_sd(runs).items():
            assert f"{frame.loc[name, key]:.3f}" == cell.split(" ")[0]


def test_evaluate_score_returns_each_seeds_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = np.array([0.1, 0.9, 0.4])
    truth = np.array([False, True, True])
    tables = {"T": {"model": {"f1": 0.5}}}
    monkeypatch.setattr(
        evaluation,
        "scored_seed",
        lambda model, seed: evaluation.ScoredSeed(tables, scores + seed, truth),
    )
    frames, curves = evaluation.evaluate_score(None, (0, 2))  # type: ignore[arg-type]
    assert list(curves) == ["seed 0", "seed 2"]
    np.testing.assert_array_equal(curves["seed 2"][0], scores + 2)
    np.testing.assert_array_equal(curves["seed 2"][1], [0, 1, 1])
    assert curves["seed 2"][1].dtype == np.int_
    assert frame_rows(frames["T"]) == {"model": {"f1": "0.500 ± 0.000"}}


def test_evaluate_seed_is_scored_seeds_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = {"T": {"model": {"f1": 0.5}}}
    monkeypatch.setattr(
        evaluation,
        "scored_seed",
        lambda model, seed: evaluation.ScoredSeed(
            tables, np.zeros(1), np.zeros(1, bool)
        ),
    )
    assert evaluation.evaluate_seed(None, 0) is tables  # type: ignore[arg-type]


def test_every_main_is_listed() -> None:
    modules = {module for module, _ in STEPS.values()}
    mains = {
        name
        for module in modules
        for name, _ in inspect.getmembers(module, inspect.isfunction)
        if name.endswith("_main")
        and getattr(module, name).__module__ == module.__name__
    }
    assert mains == set(STEPS)


def test_step_names_are_unique() -> None:
    names = [step for _, steps in STEPS.values() for step in steps]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("main", list(STEPS))
def test_main_steps_exist(main: str) -> None:
    """Each step is a module-level function with a return type, called by the main
    in this order."""
    module, steps = STEPS[main]
    source = inspect.getsource(getattr(module, main))
    calls = []
    for step in steps:
        function = getattr(module, step, None)
        assert inspect.isfunction(function), f"{module.__name__}.{step} is missing"
        assert function.__module__ == module.__name__
        assert function.__qualname__ == step  # module level, not nested
        assert (
            inspect.signature(function).return_annotation is not inspect.Parameter.empty
        )
        assert f"{step}(" in source, f"{main} does not call {step}"
        calls.append(source.index(f"{step}("))
    assert calls == sorted(calls), f"{main} calls its steps out of order"

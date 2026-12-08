"""The long-window model's Kalman tuning (#66), moved out of the notebook.

Section 12 of the old notebook: ``long_kalman_main`` searches around section 11's
pick (``cleaning``) for the long model's cleaning setup.
"""

import json
from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from guardian_layer.utils.config import KalmanSettings, LongWindowSettings, get_settings
from guardian_layer.utils.schema import BoolArray, IntArray, WindowDataset
from research.shared.arrays.schema import LongTableSpec
from research.shared.cleaning import (
    ScoredSetups,
    extend_grid,
    pick_setup,
    ratio_step,
    scale_step,
    setup_name,
)
from research.shared.evaluation import Metrics
from research.shared.long_scoring import (
    long_fit,
    long_report,
    long_scores,
    long_splits,
)
from research.shared.long_window import (
    ensure_long_tables,
    long_columns,
    long_keys,
    long_table,
)
from research.shared.optimization import class_index, default_classes
from research.shared.report import frame_rows, markdown_table, mean_sd, rows_frame
from research.shared.settings import get_research_settings

# noise mode -> the setting that holds its smoothing strength, and its grid step
STRENGTHS: dict[str, tuple[str, Callable[[float, int], float]]] = {
    "fixed": ("process_ratio", ratio_step),
    "estimated": ("process_scale", scale_step),
}


def long_settings(setup: KalmanSettings | None) -> LongWindowSettings:
    """The long-window settings with this Kalman cleaning; None: no cleaning."""
    long_window = get_settings().long_window
    if setup is None:
        return long_window.model_copy(update={"clean_method": "none"})
    return long_window.model_copy(update={"clean_method": "kalman", "kalman": setup})


def strength_of(setup: KalmanSettings) -> float:
    return getattr(setup, STRENGTHS[setup.noise][0])


def with_strength(setup: KalmanSettings, value: float) -> KalmanSettings:
    # 6 significant digits: 0.3 * 3 is 0.9000000000000001, and the pick goes to
    # settings.yaml as it prints
    return setup.model_copy(update={STRENGTHS[setup.noise][0]: float(f"{value:.6g}")})


def long_setups(pick: KalmanSettings) -> list[KalmanSettings]:
    """Section 11's pick, its strength one step down and one step up, and the pick
    with the other mode."""
    other_mode = get_research_settings().cleaning.other_mode
    step, value = STRENGTHS[pick.noise][1], strength_of(pick)
    return [
        pick,
        with_strength(pick, step(value, -1)),
        with_strength(pick, step(value, 1)),
        pick.model_copy(update={"mode": other_mode[pick.mode]}),
    ]


def long_unseen(
    data: WindowDataset,
    early: BoolArray,
    late: BoolArray,
    truth: IntArray,
    keys: tuple[str, ...] | None = None,
    columns: tuple[str, ...] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Test 4 on validation rows: per source, the PR-AUC on its validation rows of a
    model fitted on the other sources, as unseen_<source> (sources with both classes
    there); unseen_mean over them. ``keys`` default to long_keys(), ``columns`` to
    long_columns()."""
    if keys is None:
        keys = long_keys()
    if columns is None:
        columns = long_columns()
    long_tune_window = get_research_settings().cleaning.long_tune_window
    index = [columns.index(key) for key in keys]
    scores = {}
    for source in np.unique(data.dataset):
        own = data.dataset == source
        rows = late & own
        positive = truth[rows] > 0
        if positive.all() or not positive.any() or not (early & ~own).any():
            continue
        model, _ = long_fit(
            data, early & ~own, late & ~own, keys, long_tune_window, columns, params
        )
        predicted = model.score(data.features[rows][:, index])
        scores[f"unseen_{source}"] = float(average_precision_score(positive, predicted))
    return scores | {"unseen_mean": float(np.mean(list(scores.values())))}


def long_tune_score(setup: KalmanSettings | None) -> Metrics:
    """One long setup (None: no cleaning) on seed 0's validation rows: the model
    fitted on every source (PR-AUC, false alarms per sensor-day at its budget
    threshold, stuck and drift recall) and the unseen sources."""
    settings = get_research_settings()
    window = settings.cleaning.long_tune_window
    data = long_table(
        window,
        settings.cleaning.long_tune_seed,
        settings.long_window.long_sources,
        long_settings(setup),
    )
    early, late, _ = long_splits(data)
    truth = class_index(data, default_classes())
    model, _ = long_fit(data, early, late, long_keys(), window)
    scores, flagged = long_scores(model, data, late)
    report = long_report(truth[late], data.kind[late], scores, flagged, window)
    kept = ("pr_auc", "false_alarms_per_sensor_day", "recall_stuck", "recall_drift")
    return {f"val_{key}": report[key] for key in kept} | long_unseen(
        data, early, late, truth
    )


def long_score_setups(setups: list[KalmanSettings], scored: ScoredSetups) -> list[str]:
    """Score the setups not scored yet; their names."""
    names = []
    for setup in setups:
        name = setup_name(setup)
        if name not in scored:
            scored[name] = (setup, [long_tune_score(setup)])
            print(f"long: {name} done", flush=True)
        names.append(name)
    return names


def long_kalman_main(pick: KalmanSettings | None = None) -> None:
    """The long search around section 11's pick (default: the preprocess.kalman
    setting); prints the table (no cleaning first), the pick and its settings."""
    started = perf_counter()
    pick = get_settings().preprocess.kalman if pick is None else pick
    baseline = long_kalman_load(pick)
    scored, frame = long_kalman_score(pick, baseline)
    picked = pick_setup(scored)
    print("\n## Long-window Kalman tuning, seed 0, validation rows\n")
    print(markdown_table(frame_rows(frame)))
    print(f"\nseconds: {round(perf_counter() - started)}")
    print(f"picked: {picked}")
    print(f"settings: {json.dumps(scored[picked][0].model_dump())}")


def long_kalman_load(pick: KalmanSettings) -> Metrics:
    """The tables of no cleaning and of the pick's setups built first, each source
    read once (#169); no cleaning, scored as every setup is. The edge step, known
    only once the setups are scored, builds its own table later."""
    settings = get_research_settings()
    seed = settings.cleaning.long_tune_seed
    ensure_long_tables(
        settings.cleaning.long_tune_window,
        tuple(
            LongTableSpec(seed, long_settings(setup), False)
            for setup in (None, *long_setups(pick))
        ),
        settings.long_window.long_sources,
    )
    baseline = long_tune_score(None)
    print("long: no cleaning done", flush=True)
    return baseline


def long_kalman_score(
    pick: KalmanSettings, baseline: Metrics
) -> tuple[ScoredSetups, pd.DataFrame]:
    """Section 11's pick, its strength steps and other mode (long_setups), and one
    step past the edge when the best sits on it; every setup scored and the table
    (no cleaning first)."""
    cleaning = get_research_settings().cleaning
    scored: ScoredSetups = {}
    setups = long_setups(pick)
    names = long_score_setups(setups, scored)
    # the strength grid: the pick and its two steps (the other mode stands apart)
    grid = tuple(sorted(strength_of(setup) for setup in setups[:3]))
    best = scored[pick_setup({n: scored[n] for n in names[:3]})][0]
    step = STRENGTHS[pick.noise][1]
    value = extend_grid(
        grid, list(grid), strength_of(best), step, cleaning.long_edge_steps
    )
    if value is not None:
        long_score_setups([with_strength(pick, value)], scored)
    rows = {cleaning.baseline_name: mean_sd([baseline])}
    rows |= {name: mean_sd(runs) for name, (_, runs) in scored.items()}
    return scored, rows_frame(rows)

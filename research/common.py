"""Shared helpers for the #9 research on the Intel Berkeley Lab data.

Builds one feature row per sensor-window (20 s of rescaled time, non-overlapping) with
the real Preprocessor, a binary label (1 = injected fault), and metrics.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardian_layer.preprocessing import Preprocessor, feature_keys  # noqa: E402
from guardian_layer.preprocessing.decoupling import MIN_SAMPLES  # noqa: E402
from research.injection import FAULT_KINDS, inject  # noqa: E402
from research.intel_lab import (  # noqa: E402
    TYPES,
    IntArray,
    Readings,
    load,
    real_fault,
    to_messages,
)

WINDOW_SECONDS = 20  # rescaled seconds = consecutive ~31 s slots
TRAIN_SHARE = 0.7  # the first 70% of the usable windows (in time) train, the rest test
INJECTION_SEEDS = (0, 1, 2)
MODEL_SEEDS = (0, 1, 2, 3, 4)
MAX_WORKERS = 8  # memory: each worker parses the full dataset, ~0.7 GB

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Dataset:
    """One row per sensor-window."""

    features: FloatArray  # columns: feature_keys(method)
    label: BoolArray  # True = injected fault
    kind: npt.NDArray[np.str_]  # "", a FAULT_KINDS entry, or "real_fault"
    sensor_type: npt.NDArray[np.str_]
    real_fault: BoolArray  # window holds a real battery fault (kept apart)
    train: BoolArray
    out_of_range: BoolArray  # injected window with a value outside its type's range


def within_window_spreads(
    readings: Readings, groups: dict[int, IntArray], keys: list[int]
) -> dict[str, float]:
    """Per type, the median std inside one sensor-window, over the given windows.

    Faults are sized in multiples of this normal within-window variation, so they stay
    subtle, like what a last-resort model has to catch (large faults are caught by the
    rule checks). Windows with fewer than MIN_SAMPLES readings are skipped, and so are
    flat ones (std 0, e.g. light at night), which would drag the median to 0.
    """
    spreads = {}
    for name in TYPES:
        stds = np.array(
            [
                readings.values[name][groups[key]].std()
                for key in keys
                if len(groups[key]) >= MIN_SAMPLES
            ]
        )
        spreads[name] = float(np.median(stds[stds > 0])) if (stds > 0).any() else 0.0
    return spreads


def split_slot(group_start_slots: IntArray, share: float = TRAIN_SHARE) -> float:
    """Slot before which ``share`` of the usable windows start (train < split <= test).

    Cut in time, but at a quantile of the usable windows (clean, enough readings), not
    at ``share`` of the whole time range: the batteries die late, so after about day 23
    almost every reading is a real fault, and a split on raw time leaves ~60 usable
    test windows.
    """
    return float(np.quantile(group_start_slots, share))


def outside_range(name: str, values: dict[str, FloatArray], rows: IntArray) -> bool:
    """True when any of these rows holds a value outside the type's valid range."""
    _, low, high = TYPES[name]
    window = values[name][rows]
    return bool(((window < low) | (window > high)).any())


def build_dataset(method: str, injection_seed: int) -> Dataset:
    """Features of every sensor-window, after injecting faults with this seed."""
    readings, locations = load()
    fault = real_fault(readings)
    window = readings.slot // WINDOW_SECONDS

    # rows of each (window, mote), in time order (readings are sorted by slot)
    keys = window * 100 + readings.mote
    order = np.argsort(keys, kind="stable")
    bounds = np.flatnonzero(np.diff(keys[order])) + 1
    groups = {int(keys[rows[0]]): rows for rows in np.split(order, bounds)}
    clean = {key for key, rows in groups.items() if not fault[rows].any()}

    # injection targets: every type of each clean group with enough readings
    eligible = [key for key in sorted(clean) if len(groups[key]) >= MIN_SAMPLES]
    targets = [(name, groups[key]) for key in eligible for name in TYPES]
    target_keys = [(key, name) for key in eligible for name in TYPES]
    split = split_slot(
        np.array([key // 100 * WINDOW_SECONDS for key in eligible], dtype=np.int64)
    )
    train_keys = [key for key in sorted(clean) if key // 100 * WINDOW_SECONDS < split]
    spreads = within_window_spreads(readings, groups, train_keys)
    values, kinds = inject(
        readings.values, targets, spreads, np.random.default_rng(injection_seed)
    )
    injected = {
        target: kind for target, kind in zip(target_keys, kinds, strict=True) if kind
    }

    out_of_range = {
        (key, name): outside_range(name, values, groups[key])
        for (key, name) in injected
    }

    preprocessor = Preprocessor(method)
    columns = feature_keys(method)
    rows: list[list[float]] = []
    kind_column, type_column, fault_column, train_column = [], [], [], []
    range_column = []
    window_bounds = np.flatnonzero(np.diff(window)) + 1
    for window_rows in np.split(np.arange(len(readings)), window_bounds):
        number = int(window[window_rows[0]])
        messages = to_messages(readings, window_rows, locations, values)
        for sensor_id, features in preprocessor.process(messages).items():
            name, mote = sensor_id.rsplit("-", 1)
            key = number * 100 + int(mote)
            is_fault = key not in clean
            rows.append([features[column] for column in columns])
            kind_column.append(
                "real_fault" if is_fault else injected.get((key, name), "")
            )
            type_column.append(name)
            fault_column.append(is_fault)
            train_column.append(number * WINDOW_SECONDS < split)
            range_column.append(out_of_range.get((key, name), False))
    kind = np.array(kind_column)
    return Dataset(
        features=np.array(rows, dtype=np.float64),
        label=np.isin(kind, FAULT_KINDS),
        kind=kind,
        sensor_type=np.array(type_column),
        real_fault=np.array(fault_column),
        train=np.array(train_column),
        out_of_range=np.array(range_column),
    )


def report(
    truth: BoolArray,
    kind: npt.NDArray[np.str_],
    scores: FloatArray,
    predicted: BoolArray,
) -> dict[str, float]:
    """Precision/recall/F1/PR-AUC, plus recall per injected fault kind."""
    result = {
        "precision": precision_score(truth, predicted, zero_division=0),  # type: ignore
        "recall": recall_score(truth, predicted, zero_division=0),  # type: ignore
        "f1": f1_score(truth, predicted, zero_division=0),  # type: ignore
        "pr_auc": average_precision_score(truth, scores),
    }
    for fault_kind in FAULT_KINDS:
        hit = kind == fault_kind
        result[f"recall_{fault_kind}"] = (
            float(predicted[hit].mean()) if hit.any() else 0.0
        )
    return {name: float(value) for name, value in result.items()}


def mean_sd(runs: list[dict[str, float]]) -> dict[str, str]:
    """Each metric as 'mean ± sd' over runs (sample sd; 0 for one run)."""
    cells = {}
    for name in runs[0]:
        values = np.array([run[name] for run in runs])
        sd = values.std(ddof=1) if len(values) > 1 else 0.0
        cells[name] = f"{values.mean():.3f} ± {sd:.3f}"
    return cells


def markdown_table(rows: dict[str, dict[str, str]]) -> str:
    """Rows of named string cells as a markdown table."""
    columns = list(next(iter(rows.values())))
    lines = ["| | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name, cells in rows.items():
        lines.append(f"| {name} | " + " | ".join(cells[c] for c in columns) + " |")
    return "\n".join(lines)


def fit_isolation_forest(
    train: FloatArray, truth: BoolArray, test: FloatArray, seed: int
) -> tuple[FloatArray, BoolArray]:
    """Unsupervised: contamination = training positive share (IF allows <= 0.5)."""
    model = IsolationForest(
        random_state=seed,
        contamination=min(0.5, float(truth.mean())),  # type:ignore
    ).fit(train)
    return -model.score_samples(test), model.predict(test) == -1


def fit_xgboost(
    train: FloatArray, truth: BoolArray, test: FloatArray, seed: int
) -> tuple[FloatArray, BoolArray]:
    """Supervised binary (0 correct / 1 wrong), positives up-weighted."""
    positives = max(int(truth.sum()), 1)
    model = XGBClassifier(
        random_state=seed,
        n_jobs=1,  # one process per task already runs in parallel
        scale_pos_weight=(len(truth) - positives) / positives,
    ).fit(train, truth)
    scores = model.predict_proba(test)[:, 1]
    return scores, scores > 0.5

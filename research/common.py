"""Shared helpers for the #9 research scripts: labelled feature windows and metrics.

Data comes from the synthetic generator (mocks/telemetry_generator.py). Its normal
signal is a pure sine wave and it injects 7 anomaly kinds, so results only cover
what it simulates; rerun after improving the generator.
"""

import sys
from bisect import bisect_left
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (  # type: ignore[import-untyped]
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

# mocks/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardian_layer.preprocessing import Preprocessor, feature_keys  # noqa: E402
from mocks.telemetry_generator import LABELS, generate  # noqa: E402

WINDOW_SECONDS = 20
SLIDE_SECONDS = 10
TRAIN_SEEDS = (1, 2, 3)
TEST_SEEDS = (4, 5)
# the generator default (0.05 per reading) makes ~2/3 of 20 s windows anomalous;
# 0.005 keeps anomalies the minority (~10% of sensor-windows; 9.8% measured)
ANOMALY_RATE = 0.005
# Isolation Forest random_state values; repeating the fit measures seed noise
MODEL_SEEDS = (0, 1, 2, 3, 4)
ANOMALY_KINDS = tuple(label for label in LABELS if label != "normal")

Window = tuple[list[dict[str, Any]], dict[str, set[str]]]


def labelled_windows(seed: int, duration: int = 600) -> list[Window]:
    """20 s windows sliding by 10 s, each with the anomaly labels of every sensor.

    A line "arrives" at the latest timestamp seen so far, so replayed messages (old
    timestamps) land in the window where they were actually received.
    """
    telemetry, labels = generate(
        seed=seed, sensors=20, duration=duration, anomaly_rate=ANOMALY_RATE
    )
    start = datetime.fromisoformat(telemetry[0]["timestamp"])
    arrivals: list[float] = []
    for message in telemetry:
        at = (datetime.fromisoformat(message["timestamp"]) - start).total_seconds()
        arrivals.append(max(at, arrivals[-1]) if arrivals else at)

    windows = []
    for begin in range(0, duration - WINDOW_SECONDS + 1, SLIDE_SECONDS):
        first = bisect_left(arrivals, begin)
        last = bisect_left(arrivals, begin + WINDOW_SECONDS)
        sensor_labels: dict[str, set[str]] = {}
        for row in labels[first:last]:
            kinds = sensor_labels.setdefault(row["sensor_id"], set())
            if row["label"] != "normal":
                kinds.add(row["label"])
        windows.append((telemetry[first:last], sensor_labels))
    return windows


def feature_matrix(
    seeds: tuple[int, ...], method: str
) -> tuple[npt.NDArray[np.float64], list[set[str]], list[str], float]:
    """Features (one row per sensor-window), their labels, sensor types, ms/window."""
    preprocessor = Preprocessor(method)
    keys = feature_keys(method)
    rows, labels, types = [], [], []
    elapsed, count = 0.0, 0
    for seed in seeds:
        for messages, sensor_labels in labelled_windows(seed):
            began = perf_counter()
            features = preprocessor.process(messages)
            elapsed += perf_counter() - began
            count += 1
            for sensor_id, values in features.items():
                rows.append([values[key] for key in keys])
                labels.append(sensor_labels.get(sensor_id, set()))
                types.append(sensor_id.rsplit("-", 1)[0])  # generator ids: <type>-NN
    return np.array(rows), labels, types, 1000 * elapsed / count


def is_anomalous(labels: list[set[str]]) -> npt.NDArray[np.bool_]:
    return np.array([bool(kinds) for kinds in labels])


def report(
    labels: list[set[str]],
    scores: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.bool_],
) -> dict[str, float]:
    """Precision/recall/F1/PR-AUC overall, plus recall per anomaly kind."""
    truth = is_anomalous(labels)
    result = {
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "pr_auc": average_precision_score(truth, scores),
    }
    for kind in ANOMALY_KINDS:
        hit = np.array([kind in kinds for kinds in labels])
        result[f"recall_{kind}"] = float(predicted[hit].mean()) if hit.any() else 0.0
    return {name: float(value) for name, value in result.items()}


def mean_sd(runs: list[dict[str, float]]) -> dict[str, str]:
    """Each metric over repeated runs as a "mean ± sd" cell (sample sd)."""
    cells = {}
    for name in runs[0]:
        values = [run[name] for run in runs]
        cells[name] = f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"
    return cells


def markdown_table(rows: Mapping[str, Mapping[str, float | str]]) -> str:
    """Rows of named metrics as a markdown table (numbers to 3 decimals)."""
    columns = list(next(iter(rows.values())))
    lines = [
        "| | " + " | ".join(columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for name, metrics in rows.items():
        cells = " | ".join(
            value if isinstance(value, str) else f"{value:.3f}"
            for value in (metrics[column] for column in columns)
        )
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines)

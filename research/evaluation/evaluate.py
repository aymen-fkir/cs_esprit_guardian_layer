"""Evaluate the baseline anomaly model on the flood-scenario generator (#12).

The model learned on Intel Lab data (temperature, humidity, light); this scores it on
the project's own sensor types from mocks/telemetry_generator.py. Each seed's output
is cut into non-overlapping 20 s windows in arrival order, as the Guardian buffer
receives it. A sensor-window is label 1 when it holds a value fault (out_of_range,
spoofed, stuck); packet problems (duplicate, replayed, out_of_order, packet_gap) stay
0, as in the research, and the share of them flagged is reported apart.

The model is compared with two rules on the same windows (a value outside its range,
or the same value STUCK_RUN times in a row) and with rules + model, the designed
pipeline where the model is the last resort. Cells are mean ± sd over the seeds.

Run: uv run python research/evaluation/evaluate.py [model_dir]
model_dir defaults to models/anomaly_baseline, written by research/baseline/train.py.
"""

import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (  # type: ignore[import-untyped]
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardian_layer.inference import AnomalyDetector  # noqa: E402
from guardian_layer.inference.model import META_FILE  # noqa: E402
from guardian_layer.preprocessing.deduplication import deduplicate  # noqa: E402
from guardian_layer.preprocessing.features import (  # noqa: E402
    find_range,
    sensor_series,
)
from guardian_layer.preprocessing.messages import (  # noqa: E402
    Message,
    cluster_key,
    timestamp_seconds,
)
from mocks.telemetry_generator import (  # noqa: E402
    LABELS,
    PACKET_ANOMALIES,
    SENSOR_TYPES,
    VALUE_ANOMALIES,
    generate,
)
from research.common import markdown_table, mean_sd  # noqa: E402

SEEDS = (0, 1, 2)
SENSORS = 20  # generator default
DURATION = 3600  # seconds per seed: 180 windows
ANOMALY_RATE = 0.01  # ~10% of sensor-windows get a value fault, like the research's 9%
WINDOW_SECONDS = 20  # the Guardian buffer's window
STUCK_RUN = 3  # the same value this many times in a row counts as stuck
THRESHOLDS = tuple(t / 10 for t in range(1, 10))
DEFAULT_MODEL = Path("models/anomaly_baseline")

BoolArray = npt.NDArray[np.bool_]
Columns = dict[str, npt.NDArray[Any]]
Metrics = dict[str, float]


def sensor_windows(
    telemetry: list[Message], labels: list[dict[str, Any]]
) -> list[tuple[list[Message], dict[str, set[str]]]]:
    """Non-overlapping 20 s windows in arrival order, with the line labels per sensor.

    A line's arrival time is the newest timestamp seen so far: lines come in arrival
    order, and a replayed or delayed message carries an older timestamp than that.
    """
    windows: list[tuple[list[Message], dict[str, set[str]]]] = []
    start = newest = timestamp_seconds(telemetry[0])
    for message, row in zip(telemetry, labels, strict=True):
        newest = max(newest, timestamp_seconds(message))
        index = int((newest - start) // WINDOW_SECONDS)
        while len(windows) <= index:
            windows.append(([], {}))
        window, kinds = windows[index]
        window.append(message)
        kinds.setdefault(message["sensor_id"], set()).add(row["label"])
    return windows


def longest_run(values: npt.NDArray[np.float64]) -> int:
    """Length of the longest stretch of equal consecutive values."""
    best = run = 1
    for before, after in pairwise(values):
        run = run + 1 if after == before else 1
        best = max(best, run)
    return best


def rule_flags(window: list[Message]) -> dict[str, bool]:
    """Per sensor: a value outside its range, or STUCK_RUN equal values in a row.

    Same dedup and range lookup as the Preprocessor, so both see the same readings.
    """
    unique, _ = deduplicate(window)
    by_sensor: dict[str, list[Message]] = {}
    by_cluster: dict[str, list[Message]] = {}
    for message in unique:
        by_sensor.setdefault(message["sensor_id"], []).append(message)
        by_cluster.setdefault(cluster_key(message), []).append(message)
    flags = {}
    for sensor_id, messages in by_sensor.items():
        _, values = sensor_series(messages)
        value_range = find_range(messages, by_cluster[cluster_key(messages[0])])
        outside = value_range is not None and bool(
            ((values < value_range[0]) | (values > value_range[1])).any()
        )
        flags[sensor_id] = outside or longest_run(values) >= STUCK_RUN
    return flags


def score_windows(detector: AnomalyDetector, seed: int) -> Columns:
    """One row per sensor-window: type, model score, rule flag, one column per label."""
    telemetry, labels = generate(
        seed=seed, sensors=SENSORS, duration=DURATION, anomaly_rate=ANOMALY_RATE
    )
    types, scores, rules = [], [], []
    has: dict[str, list[bool]] = {label: [] for label in LABELS}
    for window, kinds in sensor_windows(telemetry, labels):
        flags = rule_flags(window)
        for sensor_id, verdict in detector.predict_window(window).items():
            types.append(sensor_id.rsplit("-", 1)[0])
            scores.append(verdict.score)
            rules.append(flags[sensor_id])
            for label in LABELS:
                has[label].append(label in kinds[sensor_id])
    return {
        "type": np.array(types),
        "score": np.array(scores, dtype=np.float64),
        "rule": np.array(rules),
        **{label: np.array(rows) for label, rows in has.items()},
    }


def share(flagged: BoolArray, rows: BoolArray) -> float:
    """Share of the given rows that are flagged (nan when there are none)."""
    return float(flagged[rows].mean()) if rows.any() else float("nan")


def base(truth: BoolArray, flagged: BoolArray) -> Metrics:
    return {
        "precision": float(precision_score(truth, flagged, zero_division=0)),  # type: ignore
        "recall": float(recall_score(truth, flagged, zero_division=0)),  # type: ignore
        "f1": float(f1_score(truth, flagged, zero_division=0)),  # type: ignore
        "false_alarms": share(flagged, ~truth),
    }


def evaluate_seed(
    detector: AnomalyDetector, seed: int
) -> dict[str, dict[str, Metrics]]:
    """Every table's rows for one seed."""
    data = score_windows(detector, seed)
    truth = np.any([data[kind] for kind in VALUE_ANOMALIES], axis=0)
    packet = np.any([data[kind] for kind in PACKET_ANOMALIES], axis=0)
    model = data["score"] > detector.model.threshold
    systems = {
        "model": model,
        "rules": data["rule"],
        "rules + model": data["rule"] | model,
    }
    types = {"all": np.ones_like(truth)} | {t: data["type"] == t for t in SENSOR_TYPES}
    no_value_fault = {"clean": ~truth & ~packet} | {
        kind: data[kind] & ~truth for kind in PACKET_ANOMALIES
    }
    return {
        "Model vs rules, all sensor types": {
            name: base(truth, flagged)
            | {f"recall_{kind}": share(flagged, data[kind]) for kind in VALUE_ANOMALIES}
            for name, flagged in systems.items()
        },
        "Model by sensor type": {
            name: {"positive_share": float(truth[rows].mean())}
            | base(truth[rows], model[rows])
            | {
                "pr_auc": float(
                    average_precision_score(truth[rows], data["score"][rows])
                )
            }
            for name, rows in types.items()
        },
        "Share flagged among windows without a value fault": {
            name: {"model": share(model, rows), "rules": share(data["rule"], rows)}
            for name, rows in no_value_fault.items()
        },
        "Model threshold sweep, all sensor types": {
            f"{threshold:.1f}": base(truth, data["score"] > threshold)
            for threshold in THRESHOLDS
        },
    }


def main(model_dir: Path = DEFAULT_MODEL) -> None:
    if not (model_dir / META_FILE).exists():
        sys.exit(f"no model in {model_dir}: run research/baseline/train.py first")
    detector = AnomalyDetector.from_directory(model_dir)
    tables: dict[str, dict[str, list[Metrics]]] = {}
    for seed in SEEDS:
        for title, rows in evaluate_seed(detector, seed).items():
            for name, metrics in rows.items():
                tables.setdefault(title, {}).setdefault(name, []).append(metrics)
    print(
        f"model: {model_dir} (method {detector.model.method}, threshold "
        f"{detector.model.threshold}); generator: seeds {SEEDS}, {SENSORS} sensors, "
        f"{DURATION} s each, anomaly rate {ANOMALY_RATE}"
    )
    for title, table in tables.items():
        print(f"\n## {title}\n")
        print(markdown_table({name: mean_sd(runs) for name, runs in table.items()}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:2]))

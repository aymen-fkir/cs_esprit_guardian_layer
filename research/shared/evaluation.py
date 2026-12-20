"""Evaluation on the flood-scenario generator and the latency benchmark.

Sections 5 and 6 of the old notebook (#12). This module never imports
``optimization``; ``optimization`` imports ``base``, ``share`` and
``sensor_windows`` from here.
"""

import logging
import os
import platform
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.ai.inference import BaselineModel
from guardian_layer.ai.inference.detector import model_verdicts
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.schema import BoolArray, FloatArray, Sensor
from research.shared.paths import research_root, resolve_model_dir
from research.shared.report import (
    frame_rows,
    markdown_table,
    mean_sd_frame,
    rows_frame,
)
from research.shared.settings import get_research_settings

# the generator moved in #127; mocks.telemetry_generator re-exports only part of it
from mocks.data_generator.telemetry_generator import (  # isort: skip
    LABELS,
    PACKET_ANOMALIES,
    SENSOR_TYPES,
    VALUE_ANOMALIES,
    generate,
)

Columns = dict[str, npt.NDArray[Any]]
Metrics = dict[str, float]
# a PR curve's input: model scores and 0/1 labels, as plot_pr_curves takes them
Curve = tuple[FloatArray, npt.NDArray[np.int_]]


@dataclass(frozen=True, slots=True)
class BenchmarkTiming:
    """How benchmark_score times the windows (the evaluation settings it reads)."""

    warmup: int
    repeats: int
    slide_seconds: int
    cold_count: int  # the window of this many sensors gets the first (cold) call


def default_model_dir() -> Path:
    """The baseline model's folder, falling back to the committed models_bin bundle."""
    configured_str = get_research_settings().common.model_dir
    configured = resolve_model_dir(configured_str)
    meta_file = get_settings().inference.meta_file
    if (configured / meta_file).exists():
        return configured
    if configured_str == "models/anomaly_baseline":
        bins = research_root() / "src" / "guardian_layer" / "ai" / "models_bin"
        candidates = [
            candidate
            for candidate in sorted(bins.glob("anomaly_baseline-*/anomaly_baseline"))
            if (candidate / meta_file).exists()
        ]
        if candidates:
            return candidates[-1]
    return configured


def sensor_windows(
    telemetry: list[Sensor], labels: list[dict[str, Any]]
) -> list[tuple[list[Sensor], dict[str, set[str]]]]:
    """Non-overlapping 20 s windows in arrival order, with the line labels per sensor.

    A line's arrival time is the newest timestamp seen so far: lines come in arrival
    order, and a replayed or delayed message carries an older timestamp than that.
    """
    window_seconds = get_research_settings().common.window_seconds
    preprocessor = PreProcess()
    windows: list[tuple[list[Sensor], dict[str, set[str]]]] = []
    start = newest = preprocessor.timestamp_seconds(telemetry[0])
    for reading, row in zip(telemetry, labels, strict=True):
        newest = max(newest, preprocessor.timestamp_seconds(reading))
        index = int((newest - start) // window_seconds)
        while len(windows) <= index:
            windows.append(([], {}))
        window, kinds = windows[index]
        window.append(reading)
        kinds.setdefault(reading.sensor_id, set()).add(row["label"])
    return windows


def longest_run(values: npt.NDArray[np.float64]) -> int:
    """Length of the longest stretch of equal consecutive values."""
    best = run = 1
    for before, after in pairwise(values):
        run = run + 1 if after == before else 1
        best = max(best, run)
    return best


def rule_flags(window: list[Sensor]) -> dict[str, bool]:
    """Per sensor: a value outside its range, or stuck_run equal values in a row.

    Same dedup and range lookup as PreProcess, so both see the same readings.
    """
    stuck_run = get_research_settings().evaluation.stuck_run
    preprocessor = PreProcess()
    unique, _ = preprocessor.deduplicate(window)
    by_sensor: dict[str, list[Sensor]] = {}
    by_cluster: dict[str, list[Sensor]] = {}
    for reading in unique:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
        by_cluster.setdefault(preprocessor.cluster_key(reading), []).append(reading)
    flags = {}
    for sensor_id, readings in by_sensor.items():
        _, values = preprocessor.sensor_series(readings)
        value_range = preprocessor.find_range(
            readings, by_cluster[preprocessor.cluster_key(readings[0])]
        )
        outside = value_range is not None and bool(
            ((values < value_range[0]) | (values > value_range[1])).any()
        )
        flags[sensor_id] = outside or longest_run(values) >= stuck_run
    return flags


def score_windows(model: BaselineModel, seed: int) -> Columns:
    """One row per sensor-window: type, model score, the model's flag (its
    threshold for the sensor's rate, as live), rule flag, one column per label."""
    settings = get_research_settings().evaluation
    telemetry, labels = generate(
        seed=seed,
        sensors=settings.sensors,
        duration=settings.duration,
        anomaly_rate=settings.anomaly_rate,
    )
    readings = [Sensor.model_validate(message) for message in telemetry]
    method = model.method
    preprocessor, decompose = PreProcess(method), Decompose()
    types, scores, flagged, rules = [], [], [], []
    has: dict[str, list[bool]] = {label: [] for label in LABELS}
    for window, kinds in sensor_windows(readings, labels):
        flags = rule_flags(window)
        features = process_window(preprocessor, decompose, method, window)
        for sensor_id, verdict in model_verdicts(
            model, features, list(features)
        ).items():
            types.append(sensor_id.rsplit("-", 1)[0])
            scores.append(verdict.score)
            flagged.append(verdict.anomalous)
            rules.append(flags[sensor_id])
            for label in LABELS:
                has[label].append(label in kinds[sensor_id])
    return {
        "type": np.array(types),
        "score": np.array(scores, dtype=np.float64),
        "flag": np.array(flagged),
        "rule": np.array(rules),
        **{label: np.array(rows) for label, rows in has.items()},
    }


def share(flagged: BoolArray, rows: BoolArray) -> float:
    """Share of the given rows that are flagged (nan when there are none)."""
    return float(flagged[rows].mean()) if rows.any() else float("nan")


def base(truth: BoolArray, flagged: BoolArray) -> Metrics:
    return {
        "precision": float(precision_score(truth, flagged, zero_division=0)),
        "recall": float(recall_score(truth, flagged, zero_division=0)),
        "f1": float(f1_score(truth, flagged, zero_division=0)),
        "false_alarms": share(flagged, ~truth),
    }


class ScoredSeed(NamedTuple):
    """evaluate_seed's tables, with the scores and value-fault truth they came from."""

    tables: dict[str, dict[str, Metrics]]
    scores: FloatArray
    truth: BoolArray


def evaluate_seed(model: BaselineModel, seed: int) -> dict[str, dict[str, Metrics]]:
    """Every table's rows for one seed."""
    return scored_seed(model, seed).tables


def scored_seed(model: BaselineModel, seed: int) -> ScoredSeed:
    """evaluate_seed's tables, and each sensor-window's model score and truth (a value
    fault), for the PR curve."""
    data = score_windows(model, seed)
    truth = np.any([data[kind] for kind in VALUE_ANOMALIES], axis=0)
    packet = np.any([data[kind] for kind in PACKET_ANOMALIES], axis=0)
    # the model's own verdicts: a model with a threshold per rate judges each
    # sensor at its rate's (for one without, the same as score > threshold)
    flag = data["flag"]
    systems = {
        "model": flag,
        "rules": data["rule"],
        "rules + model": data["rule"] | flag,
    }
    types = {"all": np.ones_like(truth)} | {t: data["type"] == t for t in SENSOR_TYPES}
    no_value_fault = {"clean": ~truth & ~packet} | {
        kind: data[kind] & ~truth for kind in PACKET_ANOMALIES
    }
    tables = {
        "Model vs rules, all sensor types": {
            name: base(truth, flagged)
            | {f"recall_{kind}": share(flagged, data[kind]) for kind in VALUE_ANOMALIES}
            for name, flagged in systems.items()
        },
        "Model by sensor type": {
            name: {"positive_share": float(truth[rows].mean())}
            | base(truth[rows], flag[rows])
            | {
                "pr_auc": float(
                    average_precision_score(truth[rows], data["score"][rows])
                )
            }
            for name, rows in types.items()
        },
        "Share flagged among windows without a value fault": {
            name: {"model": share(flag, rows), "rules": share(data["rule"], rows)}
            for name, rows in no_value_fault.items()
        },
        "Model threshold sweep, all sensor types": {
            f"{threshold:.1f}": base(truth, data["score"] > threshold)
            for threshold in get_research_settings().evaluation.thresholds
        },
    }
    return ScoredSeed(tables, data["score"], truth)


def evaluate_main(model_dir: Path | None = None) -> None:
    """Score the baseline model on the generator; ``model_dir`` defaults to the
    folder the baseline training section writes."""
    if model_dir is None:
        model_dir = default_model_dir()
    model = evaluate_load(model_dir)
    settings = get_research_settings().evaluation
    frames, _ = evaluate_score(model, settings.seeds)
    print(
        f"model: {model_dir} (method {model.method}, threshold "
        f"{model.threshold}); generator: seeds {settings.seeds}, "
        f"{settings.sensors} sensors, {settings.duration} s each, "
        f"anomaly rate {settings.anomaly_rate}"
    )
    for title, frame in frames.items():
        print(f"\n## {title}\n")
        print(markdown_table(frame_rows(frame)))


def evaluate_load(model_dir: Path) -> BaselineModel:
    """The model in ``model_dir``; exits with a hint when there is none."""
    if not (model_dir / get_settings().inference.meta_file).exists():
        sys.exit(f"no model in {model_dir}: run the baseline training section first")
    return BaselineModel.load(model_dir)


def evaluate_score(
    model: BaselineModel, seeds: tuple[int, ...]
) -> tuple[dict[str, pd.DataFrame], dict[str, Curve]]:
    """Every table over the generator seeds, as mean ± sd per row; and each seed's
    model scores and value-fault labels (all sensor types), for the PR curves."""
    tables: dict[str, dict[str, list[Metrics]]] = {}
    curves: dict[str, Curve] = {}
    for seed in seeds:
        scored = scored_seed(model, seed)
        curves[f"seed {seed}"] = (scored.scores, scored.truth.astype(np.int_))
        for title, rows in scored.tables.items():
            for name, metrics in rows.items():
                tables.setdefault(title, {}).setdefault(name, []).append(metrics)
    frames = {title: mean_sd_frame(table) for title, table in tables.items()}
    return frames, curves


def stand_in() -> BaselineModel:
    """The baseline's XGBoost settings, fitted on random rows (for timing only)."""
    default_method = get_settings().preprocess.default_method
    rng = np.random.default_rng(0)
    keys = PreProcess().feature_keys(default_method)
    inference = get_settings().inference
    features = rng.normal(size=(5_000, len(keys)))
    labels = rng.integers(0, len(inference.classes) + 1, 5_000)  # plus normal
    return BaselineModel.fit(
        features,
        labels,
        default_method,
        inference.default_threshold,
        keys,
        inference.classes,
    )


def ms(seconds: list[float], percentile: float) -> float:
    return float(np.percentile(seconds, percentile)) * 1000


def static_checks(
    preprocessor: PreProcess,
    checker: StaticCheck,
    window: list[Sensor],
    features: dict[str, dict[str, float]],
) -> None:
    """Every per-window rule check on the raw window (timed, not kept).

    Dedup is timed in preprocess, so it is not repeated here.
    """
    by_sensor: dict[str, list[Sensor]] = {}
    by_cluster: dict[str, list[Sensor]] = {}
    for reading in window:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
        by_cluster.setdefault(reading.cluster_id, []).append(reading)
    window_end = max(reading.timestamp for reading in window)
    for sensor_id, readings in by_sensor.items():
        cluster = by_cluster[readings[0].cluster_id]
        checker.out_of_range(readings, preprocessor.find_range(readings, cluster))
        checker.sensor_is_down(readings, window_end)
        # a sensor whose readings were all dropped has no row: NOT_CHECKED
        checker.spoofed_data(sensor_id, features.get(sensor_id, {}))


def benchmark_main(model_dir: Path | None = None) -> None:
    """Latency per window, split into preprocess, static checks and model; with no
    model in ``model_dir`` a stand-in is timed."""
    if model_dir is None:
        model_dir = default_model_dir()
    settings = get_research_settings().evaluation
    window_seconds = get_research_settings().common.window_seconds
    real = (model_dir / get_settings().inference.meta_file).exists()
    model, load_ms = benchmark_load(model_dir, real)
    # generator faults are not real alarms: keep them out of the logs
    logging.getLogger("guardian_layer.pipelines.static_check").setLevel(logging.ERROR)
    windows = benchmark_build(settings.sensor_counts, window_seconds)
    timing = BenchmarkTiming(
        settings.warmup,
        settings.repeats,
        settings.slide_seconds,
        settings.sensor_counts[0],
    )
    cold_ms, frame = benchmark_score(model, windows, timing)

    shown = str(model_dir) if real else "stand-in (random features, no model found)"
    print(
        f"model: {shown}; machine: {platform.machine()}, {os.cpu_count()} CPUs, "
        f"Python {platform.python_version()}"
    )
    if real:
        print(f"model load: {load_ms:.1f} ms")
    print(f"first call, {settings.sensor_counts[0]} sensors (cold): {cold_ms:.1f} ms")
    print(
        f"timed runs per row: {settings.repeats}, "
        f"after {settings.warmup} warm-up runs\n"
    )
    print(markdown_table(frame_rows(frame)))


def benchmark_load(model_dir: Path, real: bool) -> tuple[BaselineModel, float]:
    """The model in ``model_dir`` (``real``) or the stand-in, and its load time."""
    started = perf_counter()
    model = BaselineModel.load(model_dir) if real else stand_in()
    load_ms = (perf_counter() - started) * 1000
    return model, load_ms


def benchmark_build(
    sensor_counts: tuple[int, ...], window_seconds: int
) -> dict[int, list[Sensor]]:
    """One generator window per sensor count."""
    # validated up front: a Buffer already holds Sensor readings, so it is not timed
    return {
        count: [
            Sensor.model_validate(message)
            for message in generate(seed=0, sensors=count, duration=window_seconds)[0]
        ]
        for count in sensor_counts
    }


def benchmark_score(
    model: BaselineModel, windows: dict[int, list[Sensor]], timing: BenchmarkTiming
) -> tuple[float, pd.DataFrame]:
    """The first (cold) call's time and one row of timings per window."""
    method = model.method
    preprocessor, decompose, checker = PreProcess(method), Decompose(), StaticCheck()
    started = perf_counter()
    features = process_window(
        preprocessor, decompose, method, windows[timing.cold_count]
    )
    model_verdicts(model, features, list(features))
    cold_ms = (perf_counter() - started) * 1000

    rows = {}
    for count, window in windows.items():
        preprocess, checks, scoring = [], [], []
        for run in range(timing.warmup + timing.repeats):
            started = perf_counter()
            features = process_window(preprocessor, decompose, method, window)
            middle = perf_counter()
            static_checks(preprocessor, checker, window, features)
            checked = perf_counter()
            model_verdicts(model, features, list(features))
            ended = perf_counter()
            if run >= timing.warmup:
                preprocess.append(middle - started)
                checks.append(checked - middle)
                scoring.append(ended - checked)
        total = [p + c + s for p, c, s in zip(preprocess, checks, scoring, strict=True)]
        rows[f"{count} sensors"] = {
            "messages": str(len(window)),
            "preprocess p50": f"{ms(preprocess, 50):.1f} ms",
            "checks p50": f"{ms(checks, 50):.1f} ms",
            "model p50": f"{ms(scoring, 50):.1f} ms",
            "total p50": f"{ms(total, 50):.1f} ms",
            "total p95": f"{ms(total, 95):.1f} ms",
            "total p99": f"{ms(total, 99):.1f} ms",
            "sensors/s at p50": f"{count / ms(total, 50) * 1000:,.0f}",
            f"{timing.slide_seconds} s budget used at p99": (
                f"{ms(total, 99) / (timing.slide_seconds * 1000):.2%}"
            ),
        }
    return cold_ms, rows_frame(rows)

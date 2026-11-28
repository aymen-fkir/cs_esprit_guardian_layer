"""Model optimization experiments (#64), moved out of the notebook.

Section 7 of the old notebook. It imports ``base``, ``share`` and ``sensor_windows``
from ``evaluation``; ``evaluation`` never imports this module, and this module never
imports ``models`` (which imports ``fit`` from here).
"""

import logging
import math
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
)
from xgboost import XGBClassifier

from guardian_layer.ai.inference import BaselineModel
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import (
    Anomalies,
    BoolArray,
    FloatArray,
    IntArray,
    Sensor,
    SensorSummary,
    WindowDataset,
)
from research.shared.data import build_dataset, source_readings, train_kinds
from research.shared.evaluation import Metrics, base, sensor_windows, share
from research.shared.report import (
    frame_rows,
    markdown_table,
    mean_sd_frame,
)
from research.shared.settings import get_research_settings

# the generator moved in #127; mocks.telemetry_generator re-exports only part of it
from mocks.data_generator.telemetry_generator import (  # isort: skip
    VALUE_ANOMALIES,
    generate,
)

Runs = dict[str, dict[str, list[Metrics]]]  # table -> row -> one entry per run


@dataclass(frozen=True, slots=True)
class Predictor:
    """Fit on some rows, score others; with ``sensor_type``, one model per type."""

    x: FloatArray
    truth: IntArray
    keys: tuple[str, ...]
    params: dict[str, Any]
    sensor_type: npt.NDArray[np.str_] | None = None

    def __call__(
        self, rows: BoolArray, scoring: BoolArray
    ) -> tuple[FloatArray, IntArray]:
        if self.sensor_type is None:
            model = fit(self.x[rows], self.truth[rows], self.keys, **self.params)
            return model.predict(self.x[scoring])
        scores = np.zeros(int(scoring.sum()))
        named = np.zeros(int(scoring.sum()), dtype=np.int64)
        for name in np.unique(self.sensor_type):
            own = self.sensor_type == name
            model = fit(
                self.x[rows & own], self.truth[rows & own], self.keys, **self.params
            )
            scores[own[scoring]], named[own[scoring]] = model.predict(
                self.x[scoring & own]
            )
        return scores, named


def default_classes() -> tuple[Anomalies, ...]:
    """The anomaly classes the baseline model names (the service's own)."""
    return get_settings().inference.classes


def default_spoof_classes() -> tuple[Anomalies, ...]:
    """The classes plus spoofed_data, for the spoofing-as-a-class experiment."""
    return (*default_classes(), Anomalies.SPOOFED_DATA)


# cached for the run: reset_research_settings() clears it
@cache
def decoupling_keys() -> tuple[str, ...]:
    """The keys of every decoupling method except the first (``none``)."""
    methods = get_research_settings().common.methods
    method_keys = get_settings().preprocess.method_keys
    return tuple(key for method in methods[1:] for key in method_keys[method])


# cached for the run: reset_research_settings() clears it
@cache
def table_keys() -> tuple[str, ...]:
    """The columns of a window table: baseline, decoupling and per-window extras."""
    return (
        *PreProcess().feature_keys("none"),
        *decoupling_keys(),
        *get_research_settings().optimization.extra_keys,
    )


def unit_power() -> dict[str, int]:
    """How each feature changes when the values are divided by u instead of the range:
    x u^p."""
    keys = decoupling_keys()
    return {
        "mean": 1,
        "variance": 2,
        "rolling_variance_max": 2,
        "rate_of_change_mean_abs": 1,
        "rate_of_change_max_abs": 1,
        "spatial_delta_mean": 1,
        "spatial_delta_last": 1,
        **{key: 2 for key in keys if key.endswith("_energy")},
        **{key: 1 for key in keys if key.endswith("_max_abs")},
    }


def type_codes() -> dict[str, float]:
    """The numeric code of each Intel Lab sensor type, for the ``type`` column."""
    return {
        name: float(code)
        for code, name in enumerate(get_dataset_settings().intel_lab.types)
    }


def optimize_variants() -> dict[str, dict[str, Any]]:
    """name -> variant() arguments, plus "params": XGBoost settings other than the
    defaults."""
    settings = get_research_settings()
    methods = settings.common.methods
    bigger = dict(settings.optimization.bigger)
    fusion = settings.optimization.fusion
    return {
        "baseline": {},
        "type noise": {"scaling": "type noise"},
        "sensor noise": {"scaling": "sensor noise"},
        "window z-score": {"scaling": "window z-score"},
        **{method: {"method": method} for method in methods[1:]},
        **{
            f"{method} + type": {"method": method, "with_type": True}
            for method in methods
        },
        "fusion nbr": {"fusion": ("nbr",)},
        "fusion col": {"fusion": ("col",)},
        "fusion nbr + col": {"fusion": fusion},
        "one model per type": {},  # trained per type in optimize_seed
        "type noise + fusion": {"scaling": "type noise", "fusion": fusion},
        "type noise + type + fusion": {
            "scaling": "type noise",
            "with_type": True,
            "fusion": fusion,
        },
        "baseline, bigger model": {"params": bigger},
        "none + type, bigger model": {"with_type": True, "params": bigger},
        "type noise + type + fusion, bigger model": {
            "scaling": "type noise",
            "with_type": True,
            "fusion": fusion,
            "params": bigger,
        },
    }


def slope(times: FloatArray, values: FloatArray) -> float:
    """Least-squares slope per second (0 without two distinct times)."""
    centered = times - times.mean()
    spread = float(centered @ centered)
    return float(centered @ (values - values.mean())) / spread if spread else 0.0


def window_table(
    preprocessor: PreProcess, decompose: Decompose, method: str, window: list[Sensor]
) -> dict[str, dict[str, float]]:
    """process_window (method "none") plus every decoupling method and extra keys."""
    methods = get_research_settings().common.methods
    unique, counters = preprocessor.deduplicate(preprocessor.finite(window))
    by_sensor: dict[str, list[Sensor]] = {}
    by_cluster: dict[str, list[Sensor]] = {}
    for reading in unique:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
        by_cluster.setdefault(preprocessor.cluster_key(reading), []).append(reading)

    rows: dict[str, dict[str, float]] = {}
    summaries = []
    for sensor_id, readings in by_sensor.items():
        cluster = preprocessor.cluster_key(readings[0])
        value_range = preprocessor.find_range(readings, by_cluster[cluster])
        times, raw = preprocessor.sensor_series(readings)
        values = preprocessor.normalize(raw, value_range)
        grid = preprocessor.resample(times, values)
        lat, lon = preprocessor.location(readings)
        std = float(values.std())
        rows[sensor_id] = {
            **preprocessor.value_features(times, values, value_range is not None),
            **counters[sensor_id],
            **{k: v for m in methods[1:] for k, v in decompose.caller(m, grid).items()},
            "last": float(values[-1]),
            "slope": slope(times, values),
            # what normalize gives without a range: zeros for a flat window
            "z_last": (values[-1] - values.mean()) / std if np.ptp(values) else 0.0,
            "lat": math.nan if lat is None else lat,
            "lon": math.nan if lon is None else lon,
        }
        summaries.append(
            SensorSummary(
                sensor_id, cluster, lat, lon, float(values.mean()), float(values[-1])
            )
        )
    clusters: dict[str, list[SensorSummary]] = {}
    for summary in summaries:  # input order kept inside each cluster: tie order
        clusters.setdefault(summary.cluster, []).append(summary)
    for members in clusters.values():  # spatial_features, plus the peers' spread
        neighbours = preprocessor.cluster_neighbors(members)
        for summary, indices in zip(members, neighbours, strict=True):
            peers = [members[i] for i in indices]
            row = rows[summary.sensor_id]
            if not peers:
                row |= dict.fromkeys(preprocessor.settings.spatial_keys, 0.0)
                row |= dict.fromkeys(("nbr_std", "nbr_slope", "nbr_z_last"), math.nan)
                continue
            others = [rows[peer.sensor_id] for peer in peers]
            row |= {
                "spatial_delta_mean": summary.mean
                - sum(p.mean for p in peers) / len(peers),
                "spatial_delta_last": summary.last
                - sum(p.last for p in peers) / len(peers),
                "neighbor_count": float(len(peers)),
                "nbr_std": float(np.mean([math.sqrt(o["variance"]) for o in others])),
                "nbr_slope": float(np.mean([o["slope"] for o in others])),
                "nbr_z_last": float(np.mean([o["z_last"] for o in others])),
            }
    return rows


def column(data: WindowDataset, key: str) -> FloatArray:
    return data.features[:, table_keys().index(key)]


def spreads(data: WindowDataset, rows: BoolArray) -> tuple[FloatArray, FloatArray]:
    """Per row, the normal within-window std of its type and of its own sensor.

    Medians over ``rows`` with enough readings, a range and a non-flat window, in the
    unit the table is in (range-scaled); a sensor without such windows takes its type's.
    """
    std = np.sqrt(column(data, "variance"))
    usable = (
        rows
        & (column(data, "sample_count") >= get_settings().preprocess.min_samples)
        & (column(data, "has_range") == 1)
        & (std > 0)
    )
    type_spread = np.full(len(std), np.nan)
    for name in np.unique(data.sensor_type):
        own = usable & (data.sensor_type == name)
        type_spread[data.sensor_type == name] = np.median(std[own]) if own.any() else 1
    sensor_spread = type_spread.copy()
    for sensor_id in np.unique(data.sensor_id[usable]):
        own = data.sensor_id == sensor_id
        sensor_spread[own] = np.median(std[usable & own])
    return type_spread, sensor_spread


def ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    floor = get_research_settings().optimization.ratio_floor
    return np.log((numerator + floor) / (denominator + floor))


def co_located(data: WindowDataset, values: FloatArray) -> FloatArray:
    """Mean of ``values`` over the other sensors at this place in this window."""
    place = np.stack([data.window, column(data, "lat"), column(data, "lon")], axis=1)
    _, group = np.unique(place, axis=0, return_inverse=True)
    totals = np.bincount(group, values)
    counts = np.bincount(group)
    with np.errstate(invalid="ignore", divide="ignore"):  # alone: nan
        return (totals[group] - values) / (counts[group] - 1)


def previous_window(data: WindowDataset, values: FloatArray) -> FloatArray:
    """``values`` of the same sensor in the window before (nan if it was not there)."""
    order = np.lexsort((data.window, data.sensor_id))
    before = np.full(len(values), np.nan)
    same = (data.sensor_id[order][1:] == data.sensor_id[order][:-1]) & (
        np.diff(data.window[order]) == 1
    )
    before[order[1:][same]] = values[order[:-1][same]]
    return before


def variant(
    data: WindowDataset,
    spread: tuple[FloatArray, FloatArray],
    scaling: str = "range",
    method: str = "none",
    with_type: bool = False,
    fusion: tuple[str, ...] = (),
) -> tuple[FloatArray, tuple[str, ...]]:
    """Feature matrix and keys of one variant of the baseline features."""
    keys = PreProcess().feature_keys(method)
    columns = {key: column(data, key).copy() for key in keys}
    type_spread, sensor_spread = spread
    std = np.sqrt(column(data, "variance"))
    ranged = column(data, "has_range") == 1  # a sensor without one is z-scored already
    unit = {  # range-scaled values are multiplied by this
        "range": np.ones(len(std)),
        "type noise": 1 / type_spread,
        "sensor noise": 1 / sensor_spread,
        "window z-score": np.divide(1, std, out=np.zeros(len(std)), where=std > 0),
    }[scaling]
    unit = np.where(ranged, unit, 1.0)
    for key, power in unit_power().items():
        if key in columns:
            columns[key] *= unit**power
    if scaling == "window z-score":  # the no-range path of PreProcess
        columns["has_range"] = np.zeros(len(std))
        columns["mean"] = np.where(ranged, 0.0, columns["mean"])
        columns["spatial_delta_mean"] = np.where(
            ranged, 0.0, columns["spatial_delta_mean"]
        )
        delta_last = column(data, "z_last") - column(data, "nbr_z_last")
        columns["spatial_delta_last"] = np.where(
            ranged, np.nan_to_num(delta_last), columns["spatial_delta_last"]
        )
    if with_type:
        codes = type_codes()
        columns["type"] = np.array([codes[name] for name in data.sensor_type])
    noise = std / type_spread  # fusion compares spreads in each type's own noise unit
    steep = np.abs(column(data, "slope")) / type_spread
    if "nbr" in fusion:
        columns["nbr_std_ratio"] = ratio(noise, column(data, "nbr_std") / type_spread)
        columns["nbr_slope_delta"] = (
            column(data, "slope") - column(data, "nbr_slope")
        ) * unit
    if "col" in fusion:
        columns["col_std_ratio"] = ratio(noise, co_located(data, noise))
        columns["col_slope_ratio"] = ratio(steep, co_located(data, steep))
    if "delta_change" in fusion:
        delta = column(data, "spatial_delta_mean")
        columns["delta_change"] = (delta - previous_window(data, delta)) * unit
    return np.stack(list(columns.values()), axis=1), tuple(columns)


def class_index(data: WindowDataset, classes: tuple[Anomalies, ...]) -> IntArray:
    """0 normal, i = classes[i - 1]; spoof only counts when SPOOFED_DATA is a class."""
    label_of = {
        **get_dataset_settings().injection.labels,
        "spoof": Anomalies.SPOOFED_DATA,
    }
    return np.array(
        [
            classes.index(label_of[k]) + 1 if label_of.get(k) in classes else 0
            for k in data.kind
        ]
    )


def scored(
    scores: FloatArray,
    named: IntArray,
    truth: IntArray,
    kind: npt.NDArray[np.str_],
    threshold: float = 0.5,
) -> Metrics:
    """Anomaly-or-not metrics, false alarms, F1 per anomaly class, recall of stuck."""
    flagged = scores > threshold
    predicted = np.where(flagged, named, 0)
    result = base(truth > 0, flagged) | {
        "pr_auc": float(average_precision_score(truth > 0, scores))
    }
    for index, label in enumerate(default_classes(), start=1):
        result[f"f1_{label}"] = float(
            f1_score(truth == index, predicted == index, zero_division=0)
        )
    result["recall_stuck"] = share(flagged, kind == "stuck")
    return result


def fit(
    features: FloatArray,
    truth: IntArray,
    keys: tuple[str, ...],
    classes: tuple[Anomalies, ...] | None = None,
    **params: Any,
) -> BaselineModel:
    """The section 4 model on these columns; ``params`` override XGBoost settings."""
    if classes is None:
        classes = default_classes()
    if not params:
        return BaselineModel.fit(features, truth, "none", 0.5, keys, classes)
    counts = np.bincount(truth, minlength=len(classes) + 1)
    weights = len(truth) / ((len(classes) + 1) * counts[truth])  # as BaselineModel.fit
    classifier = XGBClassifier(random_state=0, **params)
    return BaselineModel(
        classifier.fit(features, truth, sample_weight=weights),
        "none",
        0.5,
        keys,
        classes,
    )


def best_threshold(scores: FloatArray, truth: IntArray) -> float:
    """The score threshold with the highest anomaly-or-not F1 on these rows."""
    precision, recall, thresholds = precision_recall_curve(truth > 0, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def late_windows(data: WindowDataset, train: BoolArray) -> BoolArray:
    """The last validation_share of the ``train`` windows, cut in each dataset's own
    windows so every source adds its late windows."""
    share_late = get_research_settings().optimization.validation_share
    late = np.zeros_like(train)
    for name in np.unique(data.dataset):
        rows = train & (data.dataset == name)
        if rows.any():
            late[rows] = data.window[rows] >= np.quantile(
                data.window[rows], 1 - share_late
            )
    return late


def evaluate(
    predict: Predictor,
    data: WindowDataset,
    truth: IntArray,
    train: BoolArray,
    test: BoolArray,
) -> Metrics:
    """Test metrics at 0.5, and at the threshold that a model trained on the first
    windows of ``train`` finds best on the last validation_share of them, cut in each
    dataset's own training windows so every source adds its late windows."""
    result = scored(*predict(train, test), truth[test], data.kind[test])
    late = late_windows(data, train)
    early = train & ~late
    scores, named = predict(early, late | test)  # one fit scores both
    on_late = late[late | test]
    threshold = best_threshold(scores[on_late], truth[late])
    picked = scored(
        scores[~on_late], named[~on_late], truth[test], data.kind[test], threshold
    )
    return result | {
        "threshold": threshold,
        **{
            f"{key} picked": picked[key]
            for key in ("f1", "recall", "false_alarms", "recall_stuck")
        },
    }


def generator_table(seed: int) -> WindowDataset:
    """The section 5 generator run as a table; label = a value fault in the window."""
    settings = get_research_settings().evaluation
    keys = table_keys()
    telemetry, labels = generate(
        seed=seed,
        sensors=settings.sensors,
        duration=settings.duration,
        anomaly_rate=settings.anomaly_rate,
    )
    readings = [Sensor.model_validate(message) for message in telemetry]
    preprocessor, decompose = PreProcess(), Decompose()
    rows, ids, numbers, faults = [], [], [], []
    for number, (window, kinds) in enumerate(sensor_windows(readings, labels)):
        table = window_table(preprocessor, decompose, "none", window)
        for sensor_id, features in table.items():
            rows.append([features[key] for key in keys])
            ids.append(sensor_id)
            numbers.append(number)
            faults.append(bool(kinds[sensor_id] & set(VALUE_ANOMALIES)))
    label, nowhere = np.array(faults), np.zeros(len(rows), dtype=bool)
    nothing = np.full(len(rows), "", dtype=np.str_)
    return WindowDataset(
        features=np.array(rows, dtype=np.float64),
        label=label,
        kind=np.where(label, "value_fault", ""),
        sensor_type=np.array([sensor_id.rsplit("-", 1)[0] for sensor_id in ids]),
        real_fault=nowhere,
        event=nowhere,
        source_label=nothing,
        train=nowhere,
        out_of_range=nowhere,
        sensor_id=np.array(ids),
        window=np.array(numbers),
        dataset=np.full(len(rows), "generator"),  # dtype=np.str_ cuts it to "g"
        spreads={},
    )


def predictor(
    x: FloatArray,
    truth: IntArray,
    keys: tuple[str, ...],
    params: dict[str, Any],
    sensor_type: npt.NDArray[np.str_] | None = None,
) -> Predictor:
    """Fit on some rows, score others; with ``sensor_type``, one model per type."""
    return Predictor(x, truth, keys, params, sensor_type)


def spoof_metrics(
    said: BoolArray, is_spoof: BoolArray, normal: BoolArray, score: FloatArray
) -> Metrics:
    """How well the windows said to be spoofed match the spoofed ones."""
    return {
        "precision": float(precision_score(is_spoof, said, zero_division=0)),
        "recall": share(said, is_spoof),
        "f1": float(f1_score(is_spoof, said, zero_division=0)),
        "normal_flagged": share(said, normal),
        "pr_auc": float(average_precision_score(is_spoof, score)),
    }


def add_run(runs: Runs, title: str, name: str, metrics: Metrics) -> None:
    """Append one run's metrics to a table row."""
    runs.setdefault(title, {}).setdefault(name, []).append(metrics)


def optimize_seed(data: WindowDataset, generators: list[WindowDataset]) -> Runs:
    """Every table's rows for one injection seed."""
    settings = get_research_settings().optimization
    types = get_dataset_settings().intel_lab.types
    all_classes, with_spoof = default_classes(), default_spoof_classes()
    runs: Runs = {}

    spread = spreads(data, data.train & (data.kind == ""))
    truth = class_index(data, all_classes)
    usable = ~data.real_fault & ~data.event & (data.kind != "spoof")
    train, test = data.train & usable, ~data.train & usable
    for name, arguments in optimize_variants().items():
        options = {k: v for k, v in arguments.items() if k != "params"}
        params = arguments.get("params", {})
        x, keys = variant(data, spread, **options)
        pooled = predictor(x, truth, keys, params)
        if name == "one model per type":
            predict = predictor(x, truth, keys, params, data.sensor_type)
        else:
            predict = pooled
        metrics = evaluate(predict, data, truth, train, test)
        add_run(runs, "All types", name, metrics)
        for held_out in types if name in settings.unseen_variants else ():
            rows = test & (data.sensor_type == held_out)
            unseen = scored(
                *pooled(train & (data.sensor_type != held_out), rows),
                truth[rows],
                data.kind[rows],
            )
            add_run(runs, "Unseen type", name, unseen)
            add_run(
                runs,
                "Unseen type, per held-out type",
                f"{name} / {held_out}",
                unseen,
            )
        if name in settings.transfer_variants:
            model = fit(x[train], truth[train], keys, **params)
            for there in generators:
                spread_there = spreads(there, np.ones(len(there.label), dtype=bool))
                scores = model.score(variant(there, spread_there, **options)[0])
                picked = base(there.label, scores > metrics["threshold"])
                add_run(
                    runs,
                    "Generator",
                    name,
                    base(there.label, scores > 0.5)
                    | {"pr_auc": float(average_precision_score(there.label, scores))}
                    | {f"{k} picked": picked[k] for k in ("recall", "false_alarms")},
                )

    spoof_truth = class_index(data, with_spoof)
    apart = data.real_fault | data.event
    train, test = data.train & ~apart, ~data.train & ~apart
    is_spoof, normal = spoof_truth[test] == len(with_spoof), spoof_truth[test] == 0
    for name, arguments in settings.spoof_variants.items():
        options: dict[str, Any] = dict(arguments)
        x, keys = variant(data, spread, **options)
        model = fit(x[train], spoof_truth[train], keys, with_spoof)
        scores, named = model.predict(x[test])
        said = (scores > 0.5) & (named == len(with_spoof))
        spoof_score = model.classifier.predict_proba(x[test])[:, -1]
        add_run(
            runs,
            "Spoofing",
            f"model, {name}",
            spoof_metrics(said, is_spoof, normal, spoof_score),
        )
    check, keys = StaticCheck(), PreProcess().feature_keys("none")
    said = np.array(
        [
            check.spoofed_data("held-out", dict(zip(keys, row, strict=False)))
            is Anomalies.SPOOFED_DATA
            for row in data.features[test]
        ]
    )
    add_run(
        runs,
        "Spoofing",
        "spoofed_data rule",
        spoof_metrics(said, is_spoof, normal, said),
    )
    return runs


def optimize_main() -> None:
    common = get_research_settings().common
    optimize_load(common.datasets)
    datasets, generators = optimize_build(common.injection_seeds, common.max_workers)
    # held-out rows are not real alarms: keep them out of the logs
    logging.getLogger("guardian_layer.pipelines.static_check").setLevel(logging.ERROR)
    for title, frame in optimize_score(datasets, generators).items():
        print(f"\n## {title}\n")
        print(markdown_table(frame_rows(frame)))


def optimize_load(datasets: tuple[str, ...]) -> None:
    """Read each source once before the workers start: a missing or refused source
    fails here, not in every worker (each worker reads the Parquet copy, #158)."""
    for name in datasets:
        source_readings(name)


def optimize_build(
    injection_seeds: tuple[int, ...], max_workers: int
) -> tuple[list[WindowDataset], list[WindowDataset]]:
    """Each injection seed's window table (in parallel) and the generator tables."""
    keys = table_keys()
    datasets = Parallel(n_jobs=min(len(injection_seeds), max_workers))(
        delayed(build_dataset)("none", seed, train_kinds(), window_table, keys)
        for seed in injection_seeds
    )
    generators = [
        generator_table(seed) for seed in get_research_settings().evaluation.seeds
    ]
    return list(datasets), generators


def optimize_score(
    datasets: list[WindowDataset], generators: list[WindowDataset]
) -> dict[str, pd.DataFrame]:
    """optimize_seed on each seed's table; every table as mean ± sd per row."""
    tables: Runs = {}
    for data in datasets:
        for title, rows in optimize_seed(data, generators).items():
            for name, metrics in rows.items():
                tables.setdefault(title, {}).setdefault(name, []).extend(metrics)
    return {title: mean_sd_frame(table) for title, table in tables.items()}

"""Model fitting and reporting experiments (#9, #10), moved out of the notebook.

Setup's ``save_model`` and sections 2 (decoupling comparison), 3 (general-model
exploration) and 4 (baseline training). ``optimization`` never imports this module.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from guardian_layer.ai.inference import BaselineModel
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import (
    Anomalies,
    BoolArray,
    FloatArray,
    IntArray,
    WindowDataset,
)
from research.shared.data import build_dataset, source_readings, train_kinds
from research.shared.exceptions import FrozenModelError
from research.shared.paths import research_root
from research.shared.report import (
    frame_rows,
    markdown_table,
    mean_sd,
    mean_sd_frame,
    report,
    rows_frame,
)
from research.shared.settings import get_research_settings

Fit = Callable[[FloatArray, BoolArray, FloatArray, int], tuple[FloatArray, BoolArray]]
CompareRuns = dict[tuple[str, str], list[dict[str, float]]]
ExploreRuns = dict[str, list[dict[str, float]]]


@dataclass(frozen=True, slots=True)
class TrainSplit:
    """train_main's rows: each row's class and which rows train and test."""

    truth_index: IntArray  # 0 normal, i = classes[i - 1]
    spoof: BoolArray  # no model class: scored by the static check
    train: BoolArray
    test: BoolArray


def save_model(model: BaselineModel, directory: Path) -> None:
    """Save the files the service loads (model.json, meta.json) and a model.joblib
    copy of the whole model for other users; the service never loads the copy."""
    model.save(directory)
    dump(model, directory / "model.joblib")


def fit_isolation_forest(
    train: FloatArray, truth: BoolArray, test: FloatArray, seed: int
) -> tuple[FloatArray, BoolArray]:
    """Unsupervised: contamination = training positive share (IF allows <= 0.5)."""
    model = IsolationForest(
        random_state=seed, contamination=min(0.5, float(truth.mean()))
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


def fit_lof(
    train: FloatArray, truth: BoolArray, test: FloatArray, seed: int
) -> tuple[FloatArray, BoolArray]:
    """Unsupervised density model on a random training subsample."""
    rng = np.random.default_rng(seed)
    # LOF is a k-NN method; the subsample keeps it fast
    size = min(get_research_settings().evaluation.lof_max_train, len(train))
    pick = rng.choice(len(train), size=size, replace=False)
    scaler = StandardScaler().fit(train[pick])
    model = LocalOutlierFactor(
        novelty=True, contamination=min(0.5, float(truth[pick].mean()))
    ).fit(scaler.transform(train[pick]))
    scaled = scaler.transform(test)
    return -model.score_samples(scaled), model.predict(scaled) == -1


def fit_logistic(
    train: FloatArray, truth: BoolArray, test: FloatArray, seed: int
) -> tuple[FloatArray, BoolArray]:
    """Supervised linear baseline on standardized features."""
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=seed
    ).fit(scaler.transform(train), truth)
    scores = model.predict_proba(scaler.transform(test))[:, 1]
    return scores, scores > 0.5


def setups() -> tuple[str, ...]:
    """The all-types reference, then one held-out sensor type per setup."""
    types = get_dataset_settings().intel_lab.types
    return ("all types", *(f"unseen {name}" for name in types))


def compare_models() -> dict[str, tuple[Fit, tuple[int, ...]]]:
    """Model name -> (fit function, seeds) of the decoupling comparison."""
    seeds = get_research_settings().common.model_seeds
    return {
        "isolation_forest": (fit_isolation_forest, seeds),
        "xgboost": (fit_xgboost, (0,)),  # deterministic for a given dataset
    }


def explore_models() -> dict[str, tuple[Fit, tuple[int, ...]]]:
    """Model name -> (fit function, seeds) of the general-model exploration."""
    seeds = get_research_settings().common.model_seeds
    return {
        "isolation_forest": (fit_isolation_forest, seeds),
        "lof": (fit_lof, seeds),
        "xgboost": (fit_xgboost, (0,)),
        "logistic_regression": (fit_logistic, (0,)),
    }


def compare_run(task: tuple[str, int]) -> tuple[str, CompareRuns]:
    """All setups and models for one (method, injection seed)."""
    method, injection_seed = task
    data = build_dataset(method, injection_seed)
    usable = ~data.real_fault & ~data.event  # kept apart: real faults, real events
    runs: CompareRuns = {}
    models = compare_models()
    for setup in setups():
        train, test = data.train & usable, ~data.train & usable
        if setup != "all types":
            held_out = setup.split()[1]
            train &= data.sensor_type != held_out
            test &= data.sensor_type == held_out
        for model, (fit, seeds) in models.items():
            for seed in seeds:
                scores, predicted = fit(
                    data.features[train], data.label[train], data.features[test], seed
                )
                runs.setdefault((model, setup), []).append(
                    report(data.label[test], data.kind[test], scores, predicted)
                )
    return method, runs


def summary_row(
    all_types: list[dict[str, float]], unseen: list[dict[str, float]]
) -> dict[str, str]:
    """All-types vs unseen-type F1 / PR-AUC (mean ± sd) and the gap of the means."""
    row = {}
    for metric in ("f1", "pr_auc"):
        gap = np.mean([r[metric] for r in all_types]) - np.mean(
            [r[metric] for r in unseen]
        )
        row[f"all types {metric}"] = mean_sd(all_types)[metric]
        row[f"unseen type {metric}"] = mean_sd(unseen)[metric]
        row[f"gap {metric}"] = f"{gap:.3f}"
    return row


def compare_main() -> None:
    common = get_research_settings().common
    compare_load(common.datasets)
    results = compare_train(common.methods, common.injection_seeds, common.max_workers)
    for model, (summary, detail) in compare_score(results, common.methods).items():
        print(f"\n## {model}: summary\n")
        print(markdown_table(frame_rows(summary)))
        print(f"\n## {model}: detail\n")
        print(markdown_table(frame_rows(detail)))


def compare_load(datasets: tuple[str, ...]) -> None:
    """Read each source once before the workers start: a missing or refused source
    fails here, not in every worker (each worker reads the Parquet copy, #158)."""
    for name in datasets:
        source_readings(name)


def compare_train(
    methods: tuple[str, ...], injection_seeds: tuple[int, ...], max_workers: int
) -> dict[str, CompareRuns]:
    """compare_run on every (method, injection seed), in parallel; runs per method."""
    tasks = [(method, seed) for method in methods for seed in injection_seeds]
    results: dict[str, CompareRuns] = {method: {} for method in methods}
    for method, runs in Parallel(n_jobs=min(len(tasks), max_workers))(
        delayed(compare_run)(task) for task in tasks
    ):
        for key, reports in runs.items():
            results[method].setdefault(key, []).extend(reports)
    return results


def compare_score(
    results: dict[str, CompareRuns], methods: tuple[str, ...]
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Per model: the summary table (a row per method) and the detail table (a row
    per method and setup)."""
    all_setups = setups()
    tables = {}
    for model in compare_models():
        summary = {
            method: summary_row(
                results[method][(model, "all types")],
                [r for s in all_setups[1:] for r in results[method][(model, s)]],
            )
            for method in methods
        }
        detail = {
            f"{method} / {setup}": mean_sd(results[method][(model, setup)])
            for method in methods
            for setup in all_setups
        }
        tables[model] = (rows_frame(summary), rows_frame(detail))
    return tables


def explore_run(method: str, injection_seed: int) -> tuple[ExploreRuns, ExploreRuns]:
    """Test metrics and real-fault check per model, for one injection seed."""
    data = build_dataset(method, injection_seed)
    usable = ~data.real_fault & ~data.event
    train, test = data.train & usable, ~data.train & usable
    normal_test = test & ~data.label
    scored = test | data.real_fault  # one prediction pass covers both checks
    metrics: ExploreRuns = {}
    checks: ExploreRuns = {}
    for model, (fit, seeds) in explore_models().items():
        for seed in seeds:
            scores, predicted = fit(
                data.features[train], data.label[train], data.features[scored], seed
            )
            in_test = test[scored]
            metrics.setdefault(model, []).append(
                report(
                    data.label[test],
                    data.kind[test],
                    scores[in_test],
                    predicted[in_test],
                )
            )
            checks.setdefault(model, []).append(
                {
                    "real_faults_flagged": float(
                        predicted[data.real_fault[scored]].mean()
                    ),
                    "false_alarms": float(predicted[normal_test[scored]].mean()),
                }
            )
    return metrics, checks


def explore_main(method: str | None = None) -> None:
    """Explore one decoupling method; ``method`` defaults to the preprocess default."""
    if method is None:
        method = get_settings().preprocess.default_method
    common = get_research_settings().common
    explore_load(common.datasets)
    metrics, checks = explore_train(method, common.injection_seeds, common.max_workers)
    injected, real = explore_score(metrics, checks)
    print(f"decoupling method: {method}\n")
    print("## Injected faults, all types\n")
    print(markdown_table(frame_rows(injected)))
    print("\n## Real battery faults\n")
    print(markdown_table(frame_rows(real)))


def explore_load(datasets: tuple[str, ...]) -> None:
    """Read each source once before the workers start: a missing or refused source
    fails here, not in every worker (each worker reads the Parquet copy, #158)."""
    for name in datasets:
        source_readings(name)


def explore_train(
    method: str, injection_seeds: tuple[int, ...], max_workers: int
) -> tuple[ExploreRuns, ExploreRuns]:
    """explore_run on every injection seed, in parallel; test metrics and real-fault
    checks per model."""
    metrics: ExploreRuns = {}
    checks: ExploreRuns = {}
    workers = min(len(injection_seeds), max_workers)
    for run_metrics, run_checks in Parallel(n_jobs=workers)(
        delayed(explore_run)(method, seed) for seed in injection_seeds
    ):
        for model, reports in run_metrics.items():
            metrics.setdefault(model, []).extend(reports)
        for model, reports in run_checks.items():
            checks.setdefault(model, []).extend(reports)
    return metrics, checks


def explore_score(
    metrics: ExploreRuns, checks: ExploreRuns
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The injected-fault and the real-fault tables (mean ± sd per model)."""
    return mean_sd_frame(metrics), mean_sd_frame(checks)


def rule_share(
    check: StaticCheck, keys: tuple[str, ...], features: FloatArray
) -> float:
    """Share of the rows the spoofed_data rule flags."""
    hits = [
        check.spoofed_data("held-out", dict(zip(keys, row, strict=True)))
        is Anomalies.SPOOFED_DATA
        for row in features
    ]
    return float(np.mean(hits)) if hits else 0.0


def train_main(
    method: str | None = None, out: Path | None = None, overwrite: bool = False
) -> None:
    """Train the #10 baseline and write it to ``out`` (default: the settings' dir).

    Raises FrozenModelError when ``out`` already holds a model, unless ``overwrite``:
    the saved baseline is the one the service ships, so retraining must be explicit.
    """
    settings = get_settings()
    if method is None:
        method = settings.preprocess.default_method
    if out is None:
        out = research_root() / get_research_settings().common.model_dir
    if (out / settings.inference.meta_file).exists() and not overwrite:
        raise FrozenModelError(f"{out} already holds a trained model; pass overwrite")
    data = train_load(method)
    classes = settings.inference.classes
    names = ["normal", *(str(label) for label in classes)]
    split = train_build(data, classes)
    model = train_train(data, split, method)
    metrics, truth, predicted = train_score(data, split, model, names)

    save_model(model, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"\nconfusion matrix, rows = truth, columns = predicted, order {names}:")
    print(confusion_matrix(truth, predicted, labels=list(range(len(names)))))


def train_load(method: str) -> WindowDataset:
    """The training dataset: the training injection seed, every train kind."""
    return build_dataset(
        method, get_research_settings().common.injection_seed, train_kinds()
    )


def train_build(data: WindowDataset, classes: tuple[Anomalies, ...]) -> TrainSplit:
    """Each row's class and the train and test rows (real faults, events and spoof
    kept apart)."""
    labels = get_dataset_settings().injection.labels
    # 0 normal, i = classes[i - 1]
    truth_index = np.array(
        [classes.index(labels[kind]) + 1 if kind in labels else 0 for kind in data.kind]
    )
    spoof = data.kind == "spoof"  # no model class: scored by the static check below
    usable = ~data.real_fault & ~data.event & ~spoof
    train, test = data.train & usable, ~data.train & usable
    return TrainSplit(truth_index, spoof, train, test)


def train_train(data: WindowDataset, split: TrainSplit, method: str) -> BaselineModel:
    """The baseline model fitted on the train rows."""
    settings = get_settings()
    return BaselineModel.fit(
        data.features[split.train],
        split.truth_index[split.train],
        method,
        settings.inference.default_threshold,
        PreProcess().feature_keys(method),
        settings.inference.classes,
    )


def train_score(
    data: WindowDataset, split: TrainSplit, model: BaselineModel, names: list[str]
) -> tuple[dict[str, float], IntArray, IntArray]:
    """The test metrics (overall, per class, the spoofed_data rule on held-out
    windows), the test rows' classes and the predicted ones."""
    test = split.test
    scores, anomaly_class = model.predict(data.features[test])
    flagged = scores > model.threshold
    predicted = np.where(flagged, anomaly_class, 0)
    truth = split.truth_index[test]
    metrics = report(truth > 0, data.kind[test], scores, flagged)
    for kind in get_dataset_settings().injection.fabricated_kinds:
        hit = data.kind[test] == kind
        metrics[f"recall_{kind}"] = float(flagged[hit].mean()) if hit.any() else 0.0
    for index, name in enumerate(names):
        is_class, said_class = truth == index, predicted == index
        metrics[f"precision_{name}"] = float(
            precision_score(is_class, said_class, zero_division=0)
        )
        metrics[f"recall_{name}"] = float(
            recall_score(is_class, said_class, zero_division=0)
        )
        metrics[f"f1_{name}"] = float(f1_score(is_class, said_class, zero_division=0))

    # the spoofed_data rule on held-out windows the model never saw
    check = StaticCheck()
    # held-out rows are not real alarms: keep them out of the logs
    logging.getLogger("guardian_layer.pipelines.static_check").setLevel(logging.ERROR)
    held_out = ~data.train & ~data.real_fault & ~data.event
    metrics["rule_recall_spoof"] = rule_share(
        check, model.keys, data.features[held_out & split.spoof]
    )
    metrics["rule_flag_rate_normal"] = rule_share(
        check, model.keys, data.features[held_out & (data.kind == "")]
    )
    return metrics, truth, predicted

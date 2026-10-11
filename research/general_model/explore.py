"""Explore training ONE anomaly model for all sensor types, and check real faults.

Intel Berkeley Lab data with injected faults (label 1), one decoupling method. Models:
Isolation Forest and LOF (no labels needed), XGBoost and logistic regression (trained
on the 0/1 labels). All-types train/test, plus the real-fault check: share of real
battery-fault windows flagged as 1, and false alarms on normal test windows.

Run: uv run python research/general_model/explore.py [method]
"""

import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.neighbors import LocalOutlierFactor  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardian_layer.preprocessing import DEFAULT_METHOD  # noqa: E402
from research.common import (  # noqa: E402
    INJECTION_SEEDS,
    MAX_WORKERS,
    MODEL_SEEDS,
    BoolArray,
    FloatArray,
    build_dataset,
    fit_isolation_forest,
    fit_xgboost,
    markdown_table,
    mean_sd,
    report,
)
from research.intel_lab import load  # noqa: E402

LOF_MAX_TRAIN = 20_000  # LOF is a k-NN method; subsample to keep it fast

Fit = Callable[[FloatArray, BoolArray, FloatArray, int], tuple[FloatArray, BoolArray]]


def fit_lof(
    train: FloatArray, truth: BoolArray, test: FloatArray, seed: int
) -> tuple[FloatArray, BoolArray]:
    """Unsupervised density model on a random training subsample."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(train), size=min(LOF_MAX_TRAIN, len(train)), replace=False)
    scaler = StandardScaler().fit(train[pick])
    model = LocalOutlierFactor(
        novelty=True,
        contamination=min(0.5, float(truth[pick].mean())),  # type: ignore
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


MODELS: dict[str, tuple[Fit, tuple[int, ...]]] = {
    "isolation_forest": (fit_isolation_forest, MODEL_SEEDS),
    "lof": (fit_lof, MODEL_SEEDS),
    "xgboost": (fit_xgboost, (0,)),
    "logistic_regression": (fit_logistic, (0,)),
}

Runs = dict[str, list[dict[str, float]]]


def run(method: str, injection_seed: int) -> tuple[Runs, Runs]:
    """Test metrics and real-fault check per model, for one injection seed."""
    data = build_dataset(method, injection_seed)
    usable = ~data.real_fault
    train, test = data.train & usable, ~data.train & usable
    normal_test = test & ~data.label
    scored = test | data.real_fault  # one prediction pass covers both checks
    metrics: Runs = {}
    checks: Runs = {}
    for model, (fit, seeds) in MODELS.items():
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


def main(method: str) -> None:
    metrics: Runs = {}
    checks: Runs = {}
    load()  # warm the cache once, so workers do not race to download it
    workers = min(len(INJECTION_SEEDS), MAX_WORKERS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for run_metrics, run_checks in pool.map(partial(run, method), INJECTION_SEEDS):
            for model, reports in run_metrics.items():
                metrics.setdefault(model, []).extend(reports)
            for model, reports in run_checks.items():
                checks.setdefault(model, []).extend(reports)
    print(f"decoupling method: {method}\n")
    print("## Injected faults, all types\n")
    print(markdown_table({model: mean_sd(runs) for model, runs in metrics.items()}))
    print("\n## Real battery faults\n")
    print(markdown_table({model: mean_sd(runs) for model, runs in checks.items()}))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_METHOD)

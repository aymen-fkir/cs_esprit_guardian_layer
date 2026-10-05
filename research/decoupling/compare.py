"""Experiment 1: does each decoupling method generalize across sensor types?

Intel Berkeley Lab data with injected faults (label 1). For each method and model:
train on two sensor types and test on the third (repeated for every type), plus an
all-types reference. The generalization gap is all-types score minus mean unseen-type
score. Runs (method, injection seed) tasks in parallel processes.

Run: uv run python research/decoupling/compare.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.common import (  # noqa: E402
    INJECTION_SEEDS,
    MAX_WORKERS,
    MODEL_SEEDS,
    build_dataset,
    fit_isolation_forest,
    fit_xgboost,
    markdown_table,
    mean_sd,
    report,
)
from research.intel_lab import TYPES, load  # noqa: E402

METHODS = ("none", "fft", "haar", "db4", "ssa")
SETUPS = ("all types", *(f"unseen {name}" for name in TYPES))
MODELS = {
    "isolation_forest": (fit_isolation_forest, MODEL_SEEDS),
    "xgboost": (fit_xgboost, (0,)),  # deterministic for a given dataset
}

Runs = dict[tuple[str, str], list[dict[str, float]]]


def run(task: tuple[str, int]) -> tuple[str, Runs]:
    """All setups and models for one (method, injection seed)."""
    method, injection_seed = task
    data = build_dataset(method, injection_seed)
    usable = ~data.real_fault  # real faults are only for the real-fault check
    runs: Runs = {}
    for setup in SETUPS:
        train, test = data.train & usable, ~data.train & usable
        if setup != "all types":
            held_out = setup.split()[1]
            train &= data.sensor_type != held_out
            test &= data.sensor_type == held_out
        for model, (fit, seeds) in MODELS.items():
            for seed in seeds:
                scores, predicted = fit(
                    data.features[train], data.label[train], data.features[test], seed
                )
                runs.setdefault((model, setup), []).append(
                    report(data.label[test], data.kind[test], scores, predicted)
                )
    return method, runs


def summary_row(all_types: list[dict[str, float]], unseen: list[dict[str, float]]):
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


def main() -> None:
    tasks = [(method, seed) for method in METHODS for seed in INJECTION_SEEDS]
    results: dict[str, Runs] = {method: {} for method in METHODS}
    load()  # warm the cache once, so workers do not race to download it
    with ProcessPoolExecutor(max_workers=min(len(tasks), MAX_WORKERS)) as pool:
        for method, runs in pool.map(run, tasks):
            for key, reports in runs.items():
                results[method].setdefault(key, []).extend(reports)

    for model in MODELS:
        summary = {
            method: summary_row(
                results[method][(model, "all types")],
                [r for s in SETUPS[1:] for r in results[method][(model, s)]],
            )
            for method in METHODS
        }
        print(f"\n## {model}: summary\n")
        print(markdown_table(summary))
        detail = {
            f"{method} / {setup}": mean_sd(results[method][(model, setup)])
            for method in METHODS
            for setup in SETUPS
        }
        print(f"\n## {model}: detail\n")
        print(markdown_table(detail))


if __name__ == "__main__":
    main()

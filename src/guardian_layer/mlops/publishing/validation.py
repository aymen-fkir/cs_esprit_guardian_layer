"""Pure validation of training inputs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

REQUIRED_METRICS = {
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "fpr",
    "roc_auc_ovr_macro",
    "model_size_mb",
}
REQUIRED_ARTIFACTS = {
    "confusion_matrix.png",
    "roc_curve_ovr.png",
    "pr_curve_ovr.png",
    "metrics.json",
    "model/model.json",
    "model/meta.json",
}
SPLIT_NAMES = ("train", "val", "test")


def validate_inputs(
    run_dir: Path,
    metrics: Mapping[str, float],
    split_sizes: Mapping[str, int],
) -> None:
    missing_metrics = sorted(REQUIRED_METRICS - metrics.keys())
    if missing_metrics:
        raise ValueError(f"Required MLflow metrics are missing: {missing_metrics}")
    invalid_metrics = sorted(
        name for name in REQUIRED_METRICS if not math.isfinite(metrics[name])
    )
    if invalid_metrics:
        raise ValueError(f"Required MLflow metrics are not finite: {invalid_metrics}")
    if set(split_sizes) != set(SPLIT_NAMES) or any(
        size <= 0 for size in split_sizes.values()
    ):
        raise ValueError(
            "MLflow training split sizes must provide non-empty train, val, and test."
        )
    missing_artifacts = sorted(
        artifact
        for artifact in REQUIRED_ARTIFACTS
        if not (run_dir / artifact).is_file()
    )
    if missing_artifacts:
        raise FileNotFoundError(
            f"Required training artifacts are missing: {missing_artifacts}"
        )

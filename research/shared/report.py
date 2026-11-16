"""Metrics and table helpers shared by the research experiments (#134)."""

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import BoolArray, FloatArray


def report(
    truth: BoolArray,
    kind: npt.NDArray[np.str_],
    scores: FloatArray,
    predicted: BoolArray,
) -> dict[str, float]:
    """Precision/recall/F1/PR-AUC, plus recall per injected fault kind."""
    result = {
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "pr_auc": average_precision_score(truth, scores),
    }
    for fault_kind in get_dataset_settings().injection.fault_kinds:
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

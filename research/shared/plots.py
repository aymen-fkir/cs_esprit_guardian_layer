"""Plot helpers for the topic notebooks.

Figures are built with `Figure()` directly, not `pyplot`: no backend switch,
no global state, and no window opens. The notebook displays the returned figure.
"""

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve


def plot_pr_curves(
    scores: Mapping[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]],
) -> Figure:
    """One precision-recall line per model; each value is (scores, labels)."""
    figure = Figure(figsize=(6, 4))
    axis = figure.subplots()
    for name, (model_scores, labels) in scores.items():
        precision, recall, _ = precision_recall_curve(labels, model_scores)
        axis.plot(recall, precision, label=name)
    axis.set_title("Precision-recall curves")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.legend()
    return figure


def plot_false_alarms(frame: pd.DataFrame, by: str) -> Figure:
    """One bar per row of `frame`, height from column `by`, labelled by the index."""
    figure = Figure(figsize=(6, 4))
    axis = figure.subplots()
    axis.bar([str(label) for label in frame.index], frame[by].to_numpy())
    index_name = str(frame.index.name or "row")
    axis.set_title(f"False alarms by {index_name}")
    axis.set_xlabel(index_name)
    axis.set_ylabel(by)
    return figure


def plot_fault_examples(
    clean: npt.NDArray[np.float64],
    faulty: Mapping[str, npt.NDArray[np.float64]],
) -> Figure:
    """The clean series on top, then one subplot per faulty series."""
    figure = Figure(figsize=(8, 2.5 * (1 + len(faulty))))
    axes = figure.subplots(1 + len(faulty), 1, sharex=True)
    series = {"clean": clean, **faulty}
    for axis, (name, values) in zip(np.atleast_1d(axes), series.items(), strict=True):
        axis.plot(values)
        axis.set_title(name)
        axis.set_ylabel("value")
    figure.axes[-1].set_xlabel("sample")
    figure.suptitle("Clean series and injected faults")
    figure.tight_layout()
    return figure

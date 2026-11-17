import numpy as np
import pandas as pd

from research.shared.plots import plot_false_alarms, plot_pr_curves


def test_pr_curves_draw_one_line_per_model() -> None:
    labels = np.array([0, 0, 1, 1, 0, 1])
    scores = {
        "a": (np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7]), labels),
        "b": (np.array([0.4, 0.1, 0.6, 0.5, 0.2, 0.9]), labels),
    }
    figure = plot_pr_curves(scores)
    (axis,) = figure.axes
    legend = axis.get_legend()
    assert legend is not None
    assert len(axis.lines) == 2
    assert len(legend.get_texts()) == 2
    assert figure.get_suptitle() or axis.get_title()
    assert axis.get_xlabel()
    assert axis.get_ylabel()


def test_false_alarms_draw_one_bar_per_row() -> None:
    frame = pd.DataFrame({"false_alarms": [3, 1, 4]}, index=pd.Index(["x", "y", "z"]))
    figure = plot_false_alarms(frame, "false_alarms")
    (axis,) = figure.axes
    assert len(axis.patches) == 3
    assert [t.get_text() for t in axis.get_xticklabels()] == ["x", "y", "z"]
    assert axis.get_title()
    assert axis.get_xlabel()
    assert axis.get_ylabel()

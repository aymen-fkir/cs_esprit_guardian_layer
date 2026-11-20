"""The report helpers moved out of the notebook (#134)."""

import numpy as np

from research.shared.report import markdown_table, mean_sd, report


def test_markdown_table_layout() -> None:
    table = markdown_table({"a": {"x": "1", "y": "2"}, "b": {"x": "3", "y": "4"}})
    assert table.splitlines() == [
        "| | x | y |",
        "|---|---|---|",
        "| a | 1 | 2 |",
        "| b | 3 | 4 |",
    ]


def test_mean_sd_formats_sample_sd() -> None:
    assert mean_sd([{"f1": 1.0}, {"f1": 3.0}]) == {"f1": "2.000 ± 1.414"}
    assert mean_sd([{"f1": 1.0}]) == {"f1": "1.000 ± 0.000"}


def test_report_has_metrics_and_recall_per_fault_kind() -> None:
    truth = np.array([True, True, False, False])
    kind = np.array(["a", "b", "ok", "ok"])
    result = report(truth, kind, np.array([0.9, 0.2, 0.1, 0.3]), truth)
    assert result["precision"] == result["recall"] == 1.0
    assert set(result) >= {"f1", "pr_auc"}

"""Compare signal decoupling methods (none / fft / haar) for anomaly detection.

Same Isolation Forest, same windows, only the decoupling features change.
Run: uv run python research/decoupling/compare.py
"""

import sys
from pathlib import Path

from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.common import (  # noqa: E402
    TEST_SEEDS,
    TRAIN_SEEDS,
    feature_matrix,
    is_anomalous,
    markdown_table,
    report,
)

METHODS = ("none", "fft", "haar")


def main() -> None:
    rows = {}
    for method in METHODS:
        train, train_labels, _, _ = feature_matrix(TRAIN_SEEDS, method)
        test, test_labels, _, ms_per_window = feature_matrix(TEST_SEEDS, method)
        model = IsolationForest(
            random_state=0, contamination=is_anomalous(train_labels).mean()
        ).fit(train)
        scores = -model.score_samples(test)  # higher = more anomalous
        rows[method] = {
            **report(test_labels, scores, model.predict(test) == -1),
            "ms_per_window": ms_per_window,
        }
    print(markdown_table(rows))


if __name__ == "__main__":
    main()

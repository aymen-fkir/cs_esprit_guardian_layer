"""Compare signal decoupling methods (none / fft / haar) for anomaly detection.

Same Isolation Forest, same windows, only the decoupling features change. The forest
is fit once per MODEL_SEEDS value; cells are mean ± sd over those fits.
Run: uv run python research/decoupling/compare.py
"""

import sys
from pathlib import Path

from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.common import (  # noqa: E402
    MODEL_SEEDS,
    TEST_SEEDS,
    TRAIN_SEEDS,
    feature_matrix,
    is_anomalous,
    markdown_table,
    mean_sd,
    report,
)

METHODS = ("none", "fft", "haar")


def main() -> None:
    rows: dict[str, dict[str, float | str]] = {}
    for method in METHODS:
        # features don't depend on the model seed: build them once per method
        train, train_labels, _, _ = feature_matrix(TRAIN_SEEDS, method)
        test, test_labels, _, ms_per_window = feature_matrix(TEST_SEEDS, method)
        contamination = is_anomalous(train_labels).mean()
        runs = []
        for seed in MODEL_SEEDS:
            model = IsolationForest(random_state=seed, contamination=contamination)
            scores = -model.fit(train).score_samples(test)  # higher = more anomalous
            runs.append(report(test_labels, scores, model.predict(test) == -1))
        rows[method] = {**mean_sd(runs), "ms_per_window": ms_per_window}
    print(markdown_table(rows))


if __name__ == "__main__":
    main()

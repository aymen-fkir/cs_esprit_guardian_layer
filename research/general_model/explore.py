"""Explore training ONE anomaly model for all sensor types.

Compares, on the same features:
- one model for all types vs one model per type
- unsupervised Isolation Forest vs supervised gradient boosting (sklearn's
  HistGradientBoostingClassifier, the same family as the report's XGBoost)
- leave-one-type-out: train on 3 types, test on the unseen 4th (generalization)

Run: uv run python research/general_model/explore.py [method]
"""

import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import (  # type: ignore[import-untyped]
    HistGradientBoostingClassifier,
    IsolationForest,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardian_layer.preprocessing import DEFAULT_METHOD  # noqa: E402
from research.common import (  # noqa: E402
    TEST_SEEDS,
    TRAIN_SEEDS,
    feature_matrix,
    is_anomalous,
    markdown_table,
    report,
)

Matrix = npt.NDArray[np.float64]


def isolation_forest(
    train: Matrix, truth: npt.NDArray[np.bool_], test: Matrix
) -> tuple[Matrix, npt.NDArray[np.bool_]]:
    model = IsolationForest(random_state=0, contamination=truth.mean()).fit(train)
    return -model.score_samples(test), model.predict(test) == -1


def gradient_boosting(
    train: Matrix, truth: npt.NDArray[np.bool_], test: Matrix
) -> tuple[Matrix, npt.NDArray[np.bool_]]:
    model = HistGradientBoostingClassifier(random_state=0).fit(train, truth)
    scores = model.predict_proba(test)[:, 1]
    return scores, scores > 0.5


MODELS = {"isolation_forest": isolation_forest, "gradient_boosting": gradient_boosting}


def main(method: str) -> None:
    train, train_labels, train_types, _ = feature_matrix(TRAIN_SEEDS, method)
    test, test_labels, test_types, _ = feature_matrix(TEST_SEEDS, method)
    truth = is_anomalous(train_labels)
    train_type, test_type = np.array(train_types), np.array(test_types)
    rows = {}
    for name, fit in MODELS.items():
        scores, predicted = fit(train, truth, test)
        rows[f"{name}: one model, all types"] = report(test_labels, scores, predicted)

        scores, predicted = np.zeros(len(test)), np.zeros(len(test), dtype=bool)
        for kind in sorted(set(train_types)):
            pick, use = train_type == kind, test_type == kind
            scores[use], predicted[use] = fit(train[pick], truth[pick], test[use])
        rows[f"{name}: one model per type"] = report(test_labels, scores, predicted)

        scores, predicted = np.zeros(len(test)), np.zeros(len(test), dtype=bool)
        for kind in sorted(set(train_types)):
            pick, use = train_type != kind, test_type == kind
            scores[use], predicted[use] = fit(train[pick], truth[pick], test[use])
        rows[f"{name}: unseen type"] = report(test_labels, scores, predicted)
    print(f"decoupling method: {method}\n")
    print(markdown_table(rows))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_METHOD)

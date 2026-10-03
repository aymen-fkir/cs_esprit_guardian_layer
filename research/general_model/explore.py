"""Explore training ONE anomaly model for all sensor types.

Compares, on the same features:
- one model for all types vs one model per type
- unsupervised Isolation Forest vs supervised gradient boosting (sklearn's
  HistGradientBoostingClassifier, the same family as the report's XGBoost)
- leave-one-type-out: train on 3 types, test on the unseen 4th (generalization)

Isolation Forest is fit once per MODEL_SEEDS value (cells: mean ± sd). Gradient
boosting runs once: at these data sizes it does no early stopping, so it is
deterministic and its seed changes nothing.

Run: uv run python research/general_model/explore.py [method]
"""

import sys
from collections.abc import Callable, Mapping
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
    MODEL_SEEDS,
    TEST_SEEDS,
    TRAIN_SEEDS,
    feature_matrix,
    is_anomalous,
    markdown_table,
    mean_sd,
    report,
)

Matrix = npt.NDArray[np.float64]


Fit = Callable[
    [Matrix, npt.NDArray[np.bool_], Matrix, int], tuple[Matrix, npt.NDArray[np.bool_]]
]


def isolation_forest(
    train: Matrix, truth: npt.NDArray[np.bool_], test: Matrix, seed: int
) -> tuple[Matrix, npt.NDArray[np.bool_]]:
    model = IsolationForest(random_state=seed, contamination=truth.mean()).fit(train)
    return -model.score_samples(test), model.predict(test) == -1


def gradient_boosting(
    train: Matrix, truth: npt.NDArray[np.bool_], test: Matrix, seed: int
) -> tuple[Matrix, npt.NDArray[np.bool_]]:
    model = HistGradientBoostingClassifier(random_state=seed).fit(train, truth)
    scores = model.predict_proba(test)[:, 1]
    return scores, scores > 0.5


MODELS: dict[str, tuple[Fit, tuple[int, ...]]] = {
    "isolation_forest": (isolation_forest, MODEL_SEEDS),
    "gradient_boosting": (gradient_boosting, (0,)),  # deterministic, see docstring
}
SETUPS = ("one model, all types", "one model per type", "unseen type")


def main(method: str) -> None:
    train, train_labels, train_types, _ = feature_matrix(TRAIN_SEEDS, method)
    test, test_labels, test_types, _ = feature_matrix(TEST_SEEDS, method)
    truth = is_anomalous(train_labels)
    train_type, test_type = np.array(train_types), np.array(test_types)

    def run(fit: Fit, seed: int, setup: str) -> dict[str, float]:
        if setup == "one model, all types":
            return report(test_labels, *fit(train, truth, test, seed))
        scores, predicted = np.zeros(len(test)), np.zeros(len(test), dtype=bool)
        for kind in sorted(set(train_types)):
            own = train_type == kind
            pick = own if setup == "one model per type" else ~own
            use = test_type == kind
            scores[use], predicted[use] = fit(train[pick], truth[pick], test[use], seed)
        return report(test_labels, scores, predicted)

    rows: dict[str, Mapping[str, float | str]] = {}
    for name, (fit, seeds) in MODELS.items():
        for setup in SETUPS:
            runs = [run(fit, seed, setup) for seed in seeds]
            rows[f"{name}: {setup}"] = mean_sd(runs) if len(runs) > 1 else runs[0]
    print(f"decoupling method: {method}\n")
    print(markdown_table(rows))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_METHOD)

"""Model fitting helpers moved out of the notebook (#134)."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from guardian_layer.utils.config import get_settings
from guardian_layer.utils.schema import BoolArray, FloatArray
from research.shared.exceptions import FrozenModelError
from research.shared.models import (
    compare_models,
    explore_models,
    fit_isolation_forest,
    fit_xgboost,
    setups,
    train_main,
)
from research.shared.paths import research_root

constants = json.loads(
    (research_root() / "tests/research/fixtures/baseline_134.json").read_text(
        encoding="utf-8"
    )
)["constants"]


def test_setups_match_snapshot(
    assert_same_ordered: Callable[[object, object], None],
) -> None:
    assert_same_ordered(list(setups()), constants["SETUPS"])


def test_model_registries_name_their_models_and_seeds() -> None:
    assert list(compare_models()) == ["isolation_forest", "xgboost"]
    assert list(explore_models()) == [
        "isolation_forest",
        "lof",
        "xgboost",
        "logistic_regression",
    ]
    assert compare_models()["xgboost"][1] == (0,)


def test_train_main_refuses_to_overwrite(tmp_path: Path) -> None:
    (tmp_path / get_settings().inference.meta_file).write_text("{}")
    with pytest.raises(FrozenModelError):
        train_main(out=tmp_path)


@pytest.mark.parametrize("fit", [fit_isolation_forest, fit_xgboost])
def test_fit_returns_one_score_and_flag_per_test_row(
    fit: Callable[
        [FloatArray, BoolArray, FloatArray, int], tuple[FloatArray, BoolArray]
    ],
) -> None:
    rng = np.random.default_rng(0)
    train = rng.normal(size=(60, 3))
    truth = np.arange(60) % 5 == 0
    test = rng.normal(size=(10, 3))
    scores, flagged = fit(train, truth, test, 0)
    assert scores.shape == flagged.shape == (10,)
    assert flagged.dtype == bool

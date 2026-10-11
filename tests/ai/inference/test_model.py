import numpy as np
import pytest

from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.pipelines.preprocess import PreProcess

KEYS = PreProcess().feature_keys("none")
VARIANCE = KEYS.index("variance")


def make_data(rows: int = 400, seed: int = 0):
    """Anomalous rows (label True) have a much higher variance feature."""
    rng = np.random.default_rng(seed)
    features = rng.normal(0.0, 0.1, (rows, len(KEYS)))
    labels = rng.random(rows) < 0.2
    features[labels, VARIANCE] += 5.0
    return features, labels


def test_fit_separates_anomalies():
    features, labels = make_data()
    model = BaselineModel.fit(features, labels)
    scores = model.score(features)
    assert scores[labels].min() > model.threshold > scores[~labels].max()


def test_save_load_round_trip_gives_same_scores(tmp_path):
    features, labels = make_data()
    model = BaselineModel.fit(features, labels, threshold=0.3)
    model.save(tmp_path)
    loaded = BaselineModel.load(tmp_path)
    assert loaded.threshold == 0.3
    assert loaded.method == "none"
    np.testing.assert_allclose(loaded.score(features), model.score(features))


@pytest.mark.parametrize("labels", [np.zeros(50, bool), np.ones(50, bool)])
def test_fit_needs_both_classes(labels):
    with pytest.raises(ValueError, match="both"):
        BaselineModel.fit(np.zeros((50, len(KEYS))), labels)


def test_fit_rejects_wrong_column_count():
    _, labels = make_data(50)
    with pytest.raises(ValueError, match="column"):
        BaselineModel.fit(np.zeros((50, 5)), labels)


def test_load_rejects_changed_feature_schema(tmp_path):
    features, labels = make_data()
    BaselineModel.fit(features, labels).save(tmp_path)
    meta = tmp_path / "meta.json"
    meta.write_text(meta.read_text().replace('"variance"', '"renamed"'))
    with pytest.raises(ValueError, match="feature"):
        BaselineModel.load(tmp_path)


def test_loaded_keys_match_preprocess_feature_keys(tmp_path):
    keys = PreProcess().feature_keys("haar")
    features = np.random.default_rng(0).normal(0.0, 0.1, (60, len(keys)))
    labels = np.arange(60) % 5 == 0
    BaselineModel.fit(features, labels, method="haar").save(tmp_path)
    loaded = BaselineModel.load(tmp_path)
    assert loaded.keys == PreProcess().feature_keys("haar")


def test_fit_rejects_an_empty_method_instead_of_using_the_default():
    features, labels = make_data(50)
    with pytest.raises(KeyError):
        BaselineModel.fit(features, labels, method="")

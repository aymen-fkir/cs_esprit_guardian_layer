import json

import numpy as np
import pytest

from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import Anomalies

KEYS = PreProcess().feature_keys("none")
VARIANCE = KEYS.index("variance")
FLATLINE = KEYS.index("flatline_ratio")


def make_data(rows: int = 600, seed: int = 0):
    """Class 1 rows have a high variance feature, class 2 rows a high flatline one."""
    rng = np.random.default_rng(seed)
    features = rng.normal(0.0, 0.1, (rows, len(KEYS)))
    labels = rng.choice(3, size=rows, p=(0.6, 0.2, 0.2))
    features[labels == 1, VARIANCE] += 5.0
    features[labels == 2, FLATLINE] += 5.0
    return features, labels


def test_classes_come_from_the_settings():
    features, labels = make_data()
    assert BaselineModel.fit(features, labels).classes == (
        Anomalies.SENSOR_MALFUNCTION,
        Anomalies.NOT_SENSOR_DATA,
    )


def test_fit_separates_anomalies():
    features, labels = make_data()
    model = BaselineModel.fit(features, labels)
    scores = model.score(features)
    assert scores[labels > 0].min() > model.threshold > scores[labels == 0].max()


def test_classify_names_the_anomaly_class():
    features, labels = make_data()
    model = BaselineModel.fit(features, labels)
    faulty = labels > 0
    np.testing.assert_array_equal(model.classify(features)[faulty], labels[faulty])


def test_classify_never_answers_normal():
    features, labels = make_data()
    model = BaselineModel.fit(features, labels)
    assert set(model.classify(features)) <= {1, 2}


def test_predict_gives_score_and_class_together():
    features, labels = make_data()
    model = BaselineModel.fit(features, labels)
    scores, classes = model.predict(features)
    np.testing.assert_allclose(scores, model.score(features))
    np.testing.assert_array_equal(classes, model.classify(features))


def test_save_load_round_trip_gives_same_answers(tmp_path):
    features, labels = make_data()
    model = BaselineModel.fit(features, labels, threshold=0.3)
    model.save(tmp_path)
    loaded = BaselineModel.load(tmp_path)
    assert loaded.threshold == 0.3
    assert loaded.method == "none"
    assert loaded.classes == model.classes
    np.testing.assert_allclose(loaded.score(features), model.score(features))
    np.testing.assert_array_equal(loaded.classify(features), model.classify(features))


@pytest.mark.parametrize(
    "labels",
    [
        np.zeros(60, int),  # normal only
        np.arange(60) % 2,  # class 2 missing
        np.arange(60) % 3 + 1,  # normal missing, and 3 is not a class
        np.arange(60) % 3 - 1,  # negative index
        np.arange(60) % 2 == 0,  # the old boolean labels
    ],
)
def test_fit_needs_every_class(labels):
    with pytest.raises(ValueError, match="every class"):
        BaselineModel.fit(np.zeros((60, len(KEYS))), labels)


def test_fit_rejects_wrong_column_count():
    _, labels = make_data(60)
    with pytest.raises(ValueError, match="column"):
        BaselineModel.fit(np.zeros((60, 5)), labels)


def test_load_rejects_changed_feature_schema(tmp_path):
    features, labels = make_data()
    BaselineModel.fit(features, labels).save(tmp_path)
    meta = tmp_path / "meta.json"
    meta.write_text(meta.read_text().replace('"variance"', '"renamed"'))
    with pytest.raises(ValueError, match="feature"):
        BaselineModel.load(tmp_path)


def test_load_rejects_a_changed_class_list(tmp_path):
    features, labels = make_data()
    BaselineModel.fit(features, labels).save(tmp_path)
    meta = tmp_path / "meta.json"
    meta.write_text(meta.read_text().replace('"not_sensor_data"', '"spoofed_data"'))
    with pytest.raises(ValueError, match="classes"):
        BaselineModel.load(tmp_path)


def test_load_rejects_a_model_saved_before_classes_existed(tmp_path):
    features, labels = make_data()
    BaselineModel.fit(features, labels).save(tmp_path)
    meta = tmp_path / "meta.json"
    content = json.loads(meta.read_text())
    del content["classes"]
    meta.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="classes"):
        BaselineModel.load(tmp_path)


def test_loaded_keys_match_preprocess_feature_keys(tmp_path):
    keys = PreProcess().feature_keys("haar")
    features = np.random.default_rng(0).normal(0.0, 0.1, (60, len(keys)))
    labels = np.arange(60) % 3
    BaselineModel.fit(features, labels, method="haar").save(tmp_path)
    loaded = BaselineModel.load(tmp_path)
    assert loaded.keys == PreProcess().feature_keys("haar")


def test_fit_rejects_an_empty_method_instead_of_using_the_default():
    features, labels = make_data(60)
    with pytest.raises(KeyError):
        BaselineModel.fit(features, labels, method="")

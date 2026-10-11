import numpy as np
import pytest

from guardian_layer.ai.inference import AnomalyDetector, BaselineModel, Verdict
from guardian_layer.pipelines.preprocess import PreProcess

KEYS = PreProcess().feature_keys("none")
VARIANCE = KEYS.index("variance")
FLATLINE = KEYS.index("flatline_ratio")


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    features = rng.normal(0.0, 0.1, (600, len(KEYS)))
    labels = rng.choice(3, size=600, p=(0.6, 0.2, 0.2))
    features[labels == 1, VARIANCE] += 5.0
    features[labels == 2, FLATLINE] += 5.0
    return BaselineModel.fit(features, labels)


def feature_row(variance: float) -> dict[str, float]:
    return {key: (variance if key == "variance" else 0.0) for key in KEYS}


def test_predict_features_flags_only_the_abnormal_sensor(model):
    detector = AnomalyDetector(model)
    verdicts = detector.predict_features({"a": feature_row(0.0), "b": feature_row(5.0)})
    assert verdicts["a"] == Verdict("a", verdicts["a"].score, False)
    assert verdicts["b"].anomalous and verdicts["b"].score > 0.5


def test_predict_features_empty_window(model):
    assert AnomalyDetector(model).predict_features({}) == {}


def test_from_directory_matches_in_memory_model(model, tmp_path):
    model.save(tmp_path)
    features = {"a": feature_row(5.0)}
    assert AnomalyDetector.from_directory(tmp_path).predict_features(
        features
    ) == AnomalyDetector(model).predict_features(features)


def test_predict_features_rejects_missing_feature(model):
    row = feature_row(0.0)
    del row["mean"]
    with pytest.raises(KeyError):
        AnomalyDetector(model).predict_features({"a": row})

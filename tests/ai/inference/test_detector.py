import sys
from pathlib import Path

import numpy as np
import pytest

from guardian_layer.ai.inference import AnomalyDetector, BaselineModel, Verdict
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import Sensor

# mocks/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mocks.telemetry_generator import generate  # noqa: E402

KEYS = PreProcess().feature_keys("none")
VARIANCE = KEYS.index("variance")


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    features = rng.normal(0.0, 0.1, (400, len(KEYS)))
    labels = rng.random(400) < 0.2
    features[labels, VARIANCE] += 5.0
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


def test_predict_window_returns_one_verdict_per_sensor(model):
    telemetry, _ = generate(seed=1, sensors=8, duration=20)
    readings = [Sensor.model_validate(message) for message in telemetry]
    verdicts = AnomalyDetector(model).predict_window(readings)
    assert set(verdicts) == {reading.sensor_id for reading in readings}
    assert all(0.0 <= v.score <= 1.0 for v in verdicts.values())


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

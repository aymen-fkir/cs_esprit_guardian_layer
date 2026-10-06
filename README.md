# cs_esprit_guardian_layer

## Anomaly inference

A baseline XGBoost model (`guardian_layer.inference`) that scores each sensor's
20 s processed window: 1 = the sensor gives abnormal results. It is a last
resort, run after dedup and rule checks: on injected faults the research
reports F1 about 0.565 / PR-AUC about 0.695 (`research/general_model/results.md`),
and it flags only part of real battery faults.

**Train first.** The artifact is not committed (`models/` is git-ignored). From the
repo root (about 10-20 min, downloads the Intel Lab data to
`~/.cache/guardian_layer/intel_lab` on first run):

```bash
uv run python research/baseline/train.py [method] [out_dir]
```

It writes `model.json`, `meta.json` and `metrics.json` to `models/anomaly_baseline/`
by default.

**Use.**

```python
from pathlib import Path
from guardian_layer.inference import AnomalyDetector

detector = AnomalyDetector.from_directory(Path("models/anomaly_baseline"))
verdicts = detector.predict_window(messages)  # one 20 s window of raw messages
for sensor_id, verdict in verdicts.items():
    print(sensor_id, verdict.score, verdict.anomalous)
```

`predict_window` returns `dict[str, Verdict]`, one per sensor. `Verdict` has
`sensor_id`, `score` (anomaly probability, 0-1) and `anomalous` (`score` above the
model's threshold, 0.5 by default). If the preprocessing is already done, use
`predict_features(features)` with the output of `Preprocessor.process`.

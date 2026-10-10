"""Inference latency per 20 s sensor window (#12), split into preprocessing and model.

Each window is one 20 s generator run (mocks/telemetry_generator.py): N sensors, one
reading per second each, with the generator's packet problems and value faults. Times
are wall-clock (time.perf_counter) in one process, after WARMUP untimed runs; the
model load and the first (cold) call are timed apart. A new window arrives every
SLIDE_SECONDS, so each one must be processed well within that.

Run: uv run python research/evaluation/benchmark.py [model_dir]
Without a trained model in model_dir (default models/anomaly_baseline), a stand-in is
fitted on random features with the same XGBoost settings: same tree count and depth
limit, so scoring costs about the same. Report the numbers of the real model.
"""

import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardian_layer.ai.inference import AnomalyDetector, BaselineModel  # noqa: E402
from guardian_layer.ai.inference.model import META_FILE  # noqa: E402
from guardian_layer.preprocessing import feature_keys  # noqa: E402
from mocks.telemetry_generator import generate  # noqa: E402
from research.common import markdown_table  # noqa: E402

SENSOR_COUNTS = (10, 100, 500, 1000)
WARMUP = 3
REPEATS = 50  # timed runs per sensor count; p99 of 50 runs is about the slowest one
WINDOW_SECONDS = 20
SLIDE_SECONDS = 10  # SensorBuffer.SLIDE_SECONDS: a new window every 10 s
DEFAULT_MODEL = Path("models/anomaly_baseline")


def stand_in() -> BaselineModel:
    """The baseline's XGBoost settings, fitted on random rows (for timing only)."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(5_000, len(feature_keys())))
    return BaselineModel.fit(features, rng.random(5_000) < 0.1)


def ms(seconds: list[float], percentile: float) -> float:
    return float(np.percentile(seconds, percentile)) * 1000


def main(model_dir: Path = DEFAULT_MODEL) -> None:
    real = (model_dir / META_FILE).exists()
    started = perf_counter()
    detector = AnomalyDetector(BaselineModel.load(model_dir) if real else stand_in())
    load_ms = (perf_counter() - started) * 1000

    windows = {
        count: generate(seed=0, sensors=count, duration=WINDOW_SECONDS)[0]
        for count in SENSOR_COUNTS
    }
    started = perf_counter()
    detector.predict_window(windows[SENSOR_COUNTS[0]])
    cold_ms = (perf_counter() - started) * 1000

    rows = {}
    for count, window in windows.items():
        preprocess, scoring = [], []
        for run in range(WARMUP + REPEATS):
            started = perf_counter()
            features = detector.preprocessor.process(window)
            middle = perf_counter()
            detector.predict_features(features)
            ended = perf_counter()
            if run >= WARMUP:
                preprocess.append(middle - started)
                scoring.append(ended - middle)
        total = [p + s for p, s in zip(preprocess, scoring, strict=True)]
        rows[f"{count} sensors"] = {
            "messages": str(len(window)),
            "preprocess p50": f"{ms(preprocess, 50):.1f} ms",
            "model p50": f"{ms(scoring, 50):.1f} ms",
            "total p50": f"{ms(total, 50):.1f} ms",
            "total p95": f"{ms(total, 95):.1f} ms",
            "total p99": f"{ms(total, 99):.1f} ms",
            "sensors/s at p50": f"{count / ms(total, 50) * 1000:,.0f}",
            f"{SLIDE_SECONDS} s budget used at p99": (
                f"{ms(total, 99) / (SLIDE_SECONDS * 1000):.2%}"
            ),
        }

    model = str(model_dir) if real else "stand-in (random features, no model found)"
    print(
        f"model: {model}; machine: {platform.machine()}, {os.cpu_count()} CPUs, "
        f"Python {platform.python_version()}"
    )
    if real:
        print(f"model load: {load_ms:.1f} ms")
    print(f"first call, {SENSOR_COUNTS[0]} sensors (cold): {cold_ms:.1f} ms")
    print(f"timed runs per row: {REPEATS}, after {WARMUP} warm-up runs\n")
    print(markdown_table(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:2]))

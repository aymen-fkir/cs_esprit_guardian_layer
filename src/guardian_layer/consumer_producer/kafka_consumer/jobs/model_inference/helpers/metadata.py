"""Model metadata loading, rate thresholding, and probability-to-score helpers."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from guardian_layer.models.processing import ModelMeta
from guardian_layer.pipelines.denoise import cleaning_setup
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

from ..constants import Float64Array, Int64Array


def default_meta_path() -> Path:
    """Locate ``models/short_window/meta.json`` from env, image, or repo root."""
    override = os.getenv("MODEL_META_PATH", "").strip()
    if override:
        return Path(override)
    settings = get_settings()
    relative = (
        Path(settings.dataset_builder.short_model_dir) / settings.inference.meta_file
    )
    root = find_project_root()
    if root is not None:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    image_candidate = Path("/opt/flink/usrlib") / relative
    if image_candidate.is_file():
        return image_candidate
    return relative


def _trained_cleaning(keys: tuple[str, ...]) -> dict[str, Any] | None:
    """Mirror ``ai.inference.model.trained_cleaning`` without importing xgboost."""
    settings = get_settings()
    if set(PreProcess().short_keys()) <= set(keys):
        cfg = settings.preprocess
        return cleaning_setup(cfg.clean_method, cfg.kalman)
    if set(settings.preprocess.long_keys) <= set(keys):
        long = settings.long_window
        return cleaning_setup(long.clean_method, long.kalman)
    return None


def _default_model_meta(threshold_override: float | None = None) -> ModelMeta:
    """Derive short-window ``ModelMeta`` directly from ``config/settings.yaml``."""
    settings = get_settings()
    prep = settings.preprocess
    inf = settings.inference
    keys = tuple([*prep.counter_keys, *PreProcess().short_keys()])
    threshold = float(
        inf.default_threshold if threshold_override is None else threshold_override
    )
    if not math.isfinite(threshold):
        raise ValueError(f"model threshold is not finite: {threshold}")
    return ModelMeta(
        method=prep.default_method,
        threshold=threshold,
        keys=keys,
        classes=inf.classes,
        rate_thresholds={},
        window_seconds=float(prep.max_span_seconds),
    )


def load_model_meta(
    meta_path: str | Path | None = None,
    *,
    threshold_override: float | None = None,
) -> ModelMeta:
    """Read ``meta.json`` when present, or fall back to ``config/settings.yaml``."""
    explicit_env = os.getenv("MODEL_META_PATH", "").strip()
    is_explicit = meta_path is not None or bool(explicit_env)
    path = Path(meta_path) if meta_path is not None else default_meta_path()
    if not path.is_file():
        if is_explicit:
            raise FileNotFoundError(f"Model metadata file not found: {path}")
        return _default_model_meta(threshold_override=threshold_override)

    meta = json.loads(path.read_text(encoding="utf-8"))
    files = get_settings().inference

    keys = tuple(meta["keys"])
    unknown = sorted(set(keys) - PreProcess().known_keys())
    if unknown:
        raise ValueError(
            f"model was trained on features PreProcess no longer writes: "
            f"{unknown}; retrain it"
        )

    current_cleaning = _trained_cleaning(keys)
    if current_cleaning is not None:
        saved_cleaning = meta.get("cleaning", {"clean_method": "none"})
        if saved_cleaning != current_cleaning:
            raise ValueError(
                f"model was trained with cleaning {saved_cleaning}, the settings now "
                f"apply {current_cleaning}; retrain it"
            )

    if meta.get("classes") != list(files.classes):
        raise ValueError(
            "model was trained on different classes than settings.yaml lists "
            "now; retrain it"
        )

    rates = {
        float(rate): float(t) for rate, t in meta.get("rate_thresholds", {}).items()
    }
    threshold = float(meta["threshold"])
    window_seconds = meta.get("window_seconds")
    if window_seconds is not None:
        window_seconds = float(window_seconds)

    numbers: list[float] = [threshold, *rates, *rates.values()]
    if window_seconds is not None:
        numbers.append(window_seconds)
    if threshold_override is not None:
        numbers.append(float(threshold_override))
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"model meta has a number that is not finite: {numbers}")

    if threshold_override is not None:
        threshold = float(threshold_override)
        rates = {}

    return ModelMeta(
        method=str(meta["method"]),
        threshold=threshold,
        keys=keys,
        classes=files.classes,
        rate_thresholds=rates,
        window_seconds=window_seconds,
    )


def threshold_for(
    meta: ModelMeta,
    sample_count: float,
    *,
    window_seconds: float | None = None,
) -> float:
    """Nearest rate threshold on a log scale (matches BaselineModel.threshold_for)."""
    span = meta.window_seconds if window_seconds is None else window_seconds
    if not meta.rate_thresholds or not span or sample_count <= 0:
        return meta.threshold
    rate = sample_count / span
    nearest = min(
        meta.rate_thresholds,
        key=lambda key: abs(math.log(rate / key)),
    )
    return meta.rate_thresholds[nearest]


def anomaly_scores(probabilities: npt.NDArray[Any]) -> tuple[Float64Array, Int64Array]:
    """Per row of class probabilities (column 0 = normal): ``1 - P(normal)`` and
    most likely 1-based anomaly class index."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(
            f"expected 2D probability matrix with >=2 classes, got shape {probs.shape}"
        )
    scores = 1.0 - probs[:, 0]
    classes = probs[:, 1:].argmax(axis=1).astype(np.int64) + 1
    return scores, classes

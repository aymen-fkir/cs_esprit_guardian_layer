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
from guardian_layer.utils.logger import get_logger

from ..constants import Float64Array, Int64Array

logger = get_logger(__name__)

# Flink scores live readings, so it reads the repository the production Triton serves
SERVED_ENVIRONMENT = "production"


def served_meta_path(model_dir: Path, meta_file: str) -> Path | None:
    """The meta.json of the highest version folder, the one Triton loads (#194);
    None when no version is deployed."""
    if not model_dir.is_dir():
        return None
    versions = [p.name for p in model_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    if not versions:
        return None
    return model_dir / max(versions, key=int) / meta_file


def default_meta_path(model_name: str) -> Path | None:
    """``MODEL_META_PATH`` when set, else the served version's meta.json in the
    production Triton repository (#194); None when no version is deployed."""
    return _pinned_meta_path() or served_meta_path(
        _served_model_dir(model_name), get_settings().inference.meta_file
    )


def _pinned_meta_path() -> Path | None:
    override = os.getenv("MODEL_META_PATH", "").strip()
    return Path(override) if override else None


def _served_model_dir(model_name: str) -> Path:
    environment = get_settings().triton_deploy.environments[SERVED_ENVIRONMENT]
    return Path(environment.repository_path) / model_name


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
    model_name: str = "short_window",
    threshold_override: float | None = None,
) -> ModelMeta:
    """Read the served model's ``meta.json`` (#194).

    A path that is set or found but has no file raises: a served version without
    its meta must not be scored with default thresholds. Only when no version is
    deployed at all are the ``config/settings.yaml`` defaults used, with a warning.
    """
    path = Path(meta_path) if meta_path is not None else default_meta_path(model_name)
    if path is None:
        logger.warning(
            "No deployed version of %s; using the settings thresholds", model_name
        )
        return _default_model_meta(threshold_override=threshold_override)
    if not path.is_file():
        raise FileNotFoundError(f"Model metadata file not found: {path}")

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


class ServedMeta:
    """The meta of the version Triton serves, kept in step with deploys (#194).

    Production Triton loads a deployed version at once (explicit control mode), so
    the operators look up the highest version folder on every batch and re-read
    meta.json only when it changed: a deploy adds a folder, a rollback removes one.
    Triton loads the new folder a moment later, so scores are judged with the meta of
    the version named in its reply (``for_version``). A rollback removes the folder
    before Triton stops serving it, so every meta read stays in memory.
    An explicit path (``meta_path`` or ``MODEL_META_PATH``) is never re-resolved.
    """

    def __init__(
        self,
        meta_path: str | Path | None,
        *,
        model_name: str = "short_window",
        threshold_override: float | None = None,
    ) -> None:
        self._explicit = meta_path if meta_path is not None else _pinned_meta_path()
        self._model_name = model_name
        self._threshold_override = threshold_override
        self._loaded: dict[Path | None, ModelMeta] = {}  # one small entry per version
        self._path = self._resolve()
        self._meta = self._load(self._path)

    def current(self) -> ModelMeta:
        if self._explicit is not None:
            return self._meta
        path = self._resolve()
        if path != self._path:
            # a served version without its meta raises, as at startup
            self._meta = self._load(path)
            logger.info("Model meta of %s now read from %s", self._model_name, path)
            self._path = path
        return self._meta

    def for_version(self, version: str) -> ModelMeta:
        """The meta of the version that answered a request. The current one when the
        path or the threshold is set by hand, or the reply names no version. Raises
        FileNotFoundError when that version's meta was never read and is not there."""
        set_by_hand = self._explicit is not None or self._threshold_override is not None
        if set_by_hand or not version.isdigit():
            return self.current()
        meta_file = get_settings().inference.meta_file
        return self._load(_served_model_dir(self._model_name) / version / meta_file)

    def _resolve(self) -> Path | None:
        if self._explicit is not None:
            return Path(self._explicit)
        return default_meta_path(self._model_name)

    def _load(self, path: Path | None) -> ModelMeta:
        if path not in self._loaded:
            self._loaded[path] = load_model_meta(
                path,
                model_name=self._model_name,
                threshold_override=self._threshold_override,
            )
        return self._loaded[path]


def threshold_for(
    meta: ModelMeta,
    sample_count: float,
    *,
    window_seconds: float | None = None,
) -> float:
    """Nearest rate threshold on a log scale (``ModelMeta.threshold_for``)."""
    return meta.threshold_for(sample_count, window_seconds)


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

"""Shared MLOps data structures."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetRef:
    uri: str
    hash: str


@dataclass(frozen=True)
class RunSpec:
    horizon: str
    experiment_name: str
    model_name: str
    run_name: str
    dataset: DatasetRef
    split_sizes: Mapping[str, int]
    hyperparameters: Mapping[str, str | int | float | bool]
    metrics: Mapping[str, float]
    tags: Mapping[str, str] | None = None


@dataclass(frozen=True)
class TrainingPublication:
    run_id: str
    experiment_name: str
    model_name: str
    model_version: str

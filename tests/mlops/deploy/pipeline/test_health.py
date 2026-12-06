from __future__ import annotations

from pathlib import Path

import pytest

from deploy.fakes import FakeTriton, make_export
from guardian_layer.mlops.deploy.exceptions import HealthCheckError
from guardian_layer.mlops.deploy.pipeline.health import HealthChecker
from guardian_layer.mlops.deploy.utils.schema import FetchedExport
from guardian_layer.mlops.triton.exceptions import PredictionMismatchError
from guardian_layer.mlops.triton.schema import ServedModel

M = "short_model"
PROBAS = [[0.9, 0.1], [0.2, 0.8]]


def served(tmp_path: Path, versions: tuple[str, ...]) -> FakeTriton:
    """A Triton serving the highest of `versions` of M."""
    volume = tmp_path / "volume"
    for version in versions:
        (volume / M / version).mkdir(parents=True)
    (volume / M / "config.pbtxt").write_text("cfg", encoding="utf-8")
    return FakeTriton(volume=volume, probas=PROBAS, loaded={M})


def export(tmp_path: Path) -> FetchedExport:
    return FetchedExport(make_export(tmp_path, M, "3", PROBAS), atol=1e-5)


def test_check_passes_within_atol(tmp_path: Path) -> None:
    triton = served(tmp_path, ("3",))
    comparison = HealthChecker(triton, max_batch_size=64).check(
        M, "3", export(tmp_path)
    )
    assert ("infer", M, "3") in triton.calls
    assert comparison.rows == 2


def test_check_mismatch_raises_health_check_error(tmp_path: Path) -> None:
    triton = served(tmp_path, ("3",))
    triton.probas = [[0.8, 0.2], [0.3, 0.7]]
    with pytest.raises(HealthCheckError) as caught:
        HealthChecker(triton, max_batch_size=64).check(M, "3", export(tmp_path))
    assert isinstance(caught.value.__cause__, PredictionMismatchError)


def test_check_requires_only_new_version_ready(tmp_path: Path) -> None:
    triton = served(tmp_path, ("3",))
    triton.extra_index = [ServedModel(M, "2", "READY")]
    with pytest.raises(HealthCheckError, match=r"serves \['2', '3'\]"):
        HealthChecker(triton, max_batch_size=64).check(M, "3", export(tmp_path))


def test_check_ignores_unloading_entries(tmp_path: Path) -> None:
    triton = served(tmp_path, ("3",))
    triton.extra_index = [ServedModel(M, "2", "UNLOADING")]
    HealthChecker(triton, max_batch_size=64).check(M, "3", export(tmp_path))

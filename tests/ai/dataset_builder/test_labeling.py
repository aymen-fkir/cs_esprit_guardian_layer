from __future__ import annotations

from pathlib import Path

import pytest

from guardian_layer.ai.dataset_builder.pipeline.labeling import model_version_of


def _model_dir(path: Path, joblib: bytes = b"weights") -> Path:
    path.mkdir()
    (path / "meta.json").write_bytes(b'{"keys": ["f1"]}')
    (path / "model.joblib").write_bytes(joblib)
    return path


def test_model_version_same_files_same_version(tmp_path: Path) -> None:
    a = model_version_of(_model_dir(tmp_path / "a"))
    b = model_version_of(_model_dir(tmp_path / "b"))
    assert a == b
    assert len(a) == 12


def test_model_version_changes_with_a_byte(tmp_path: Path) -> None:
    a = model_version_of(_model_dir(tmp_path / "a", b"weights"))
    b = model_version_of(_model_dir(tmp_path / "b", b"weightz"))
    assert a != b


def test_model_version_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        model_version_of(tmp_path / "nope")

"""ready_versions: what Triton actually serves for one model."""

from pathlib import Path

import pytest

from guardian_layer.mlops.deploy.utils import helpers
from guardian_layer.mlops.deploy.utils.helpers import ready_versions
from guardian_layer.mlops.triton.schema import ServedModel


def test_ready_versions_ignores_non_ready() -> None:
    index = [
        ServedModel("m", "2", "UNLOADING"),
        ServedModel("m", "10", "READY"),
        ServedModel("m", "3", "READY"),
        ServedModel("x", "1", "READY"),
    ]
    assert ready_versions(index, "m") == ["3", "10"]
    assert ready_versions(index, "y") == []


def test_project_root_without_markers_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(helpers, "find_project_root", lambda _: None)
    with pytest.raises(FileNotFoundError, match="no project root"):
        helpers.project_root()


def test_project_root_from_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    assert helpers.project_root() == tmp_path.resolve()

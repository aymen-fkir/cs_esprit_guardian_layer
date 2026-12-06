import hashlib
from datetime import UTC, datetime, timedelta, timezone

import pytest

from guardian_layer.utils.helpers import (
    epoch_seconds,
    file_sha256,
    find_project_root,
    folder_sha256,
    require_text,
)


def test_finds_the_folder_with_pyproject_toml_from_a_nested_folder(tmp_path):
    (tmp_path / "pyproject.toml").touch()
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_project_root(nested) == tmp_path


def test_finds_a_git_folder_marker(tmp_path):
    (tmp_path / ".git").mkdir()
    nested = tmp_path / "a"
    nested.mkdir()
    assert find_project_root(nested) == tmp_path


def test_nearest_marker_wins(tmp_path):
    (tmp_path / "pyproject.toml").touch()
    inner = tmp_path / "a"
    (inner / "b").mkdir(parents=True)
    (inner / "pyproject.toml").touch()
    assert find_project_root(inner / "b") == inner


def test_returns_none_when_no_marker_exists(tmp_path):
    # a marker nothing has, so the folders above the temp folder cannot match
    assert find_project_root(tmp_path, markers=("no-such-marker",)) is None


def test_default_start_finds_this_repository():
    root = find_project_root()
    assert root is not None
    assert (root / "config" / "settings.yaml").is_file()


def test_epoch_seconds_reads_a_naive_timestamp_as_utc():
    aware = datetime(2026, 10, 2, 0, 0, 5, tzinfo=UTC)
    assert epoch_seconds(aware.replace(tzinfo=None)) == aware.timestamp()


def test_epoch_seconds_keeps_an_explicit_offset():
    plus_one = datetime(2026, 10, 2, 1, 0, 5, tzinfo=timezone(timedelta(hours=1)))
    assert (
        epoch_seconds(plus_one)
        == datetime(2026, 10, 2, 0, 0, 5, tzinfo=UTC).timestamp()
    )


def test_folder_sha256_same_files_same_hash(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name / "sub").mkdir(parents=True)
        (tmp_path / name / "sub" / "f.bin").write_bytes(b"data")
    assert folder_sha256(tmp_path / "a") == folder_sha256(tmp_path / "b")


def test_folder_sha256_changes_with_a_file_name(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"data")
    before = folder_sha256(tmp_path / "a")
    (tmp_path / "a" / "x.bin").rename(tmp_path / "a" / "y.bin")
    assert folder_sha256(tmp_path / "a") != before


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"guardian" * 1000)
    assert file_sha256(path) == hashlib.sha256(b"guardian" * 1000).hexdigest()


def test_require_text_returns_text():
    assert require_text("run-1", ValueError("bad")) == "run-1"


@pytest.mark.parametrize("value", [None, "", 5])
def test_require_text_raises_the_given_error(value):
    with pytest.raises(KeyError, match="missing"):
        require_text(value, KeyError("missing"))

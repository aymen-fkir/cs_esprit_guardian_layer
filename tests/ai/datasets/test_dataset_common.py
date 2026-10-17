import gzip
from datetime import UTC, datetime

import pytest

from guardian_layer.ai.datasets import common
from guardian_layer.ai.datasets.common import (
    dataset_path,
    open_text,
    parse_float,
    to_utc,
)
from guardian_layer.utils.config import DatasetSettings


def test_relative_root_is_joined_to_the_project_root(tmp_path, monkeypatch):
    (tmp_path / "repo").mkdir()  # Linux resolves ".." only through a real folder
    monkeypatch.setattr(common, "find_project_root", lambda: tmp_path / "repo")
    target = tmp_path / "data" / "nab" / "x.csv"
    target.parent.mkdir(parents=True)
    target.write_text("")
    path = dataset_path(DatasetSettings(root="../data"), "nab", "x.csv")
    assert path.resolve() == target.resolve()


def test_absolute_root_is_used_as_is(tmp_path):
    (tmp_path / "nab").mkdir()
    (tmp_path / "nab" / "x.csv").write_text("")
    path = dataset_path(DatasetSettings(root=str(tmp_path)), "nab", "x.csv")
    assert path == tmp_path / "nab" / "x.csv"


def test_missing_file_names_the_path_and_the_setting(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"datasets\.root") as error:
        dataset_path(DatasetSettings(root=str(tmp_path)), "nab", "x.csv")
    assert "x.csv" in str(error.value)


def test_open_text_reads_plain_and_gzip(tmp_path):
    plain = tmp_path / "x.txt"
    plain.write_bytes(b"a\nb\n")  # bytes: write_text would write CRLF on Windows
    packed = tmp_path / "x.txt.gz"
    packed.write_bytes(gzip.compress(b"a\nb\n"))
    for path in (plain, packed):
        with open_text(path) as file:
            assert list(file) == ["a\n", "b\n"]


def test_to_utc_reads_naive_as_utc():
    assert to_utc("2004-02-28 01:03:16") == datetime(2004, 2, 28, 1, 3, 16, tzinfo=UTC)


def test_to_utc_converts_an_aware_time():
    assert to_utc("2020-01-01T01:00:00+01:00") == datetime(2020, 1, 1, tzinfo=UTC)


def test_to_utc_with_a_format():
    expected = datetime(2018, 1, 1, 0, 0, 6, tzinfo=UTC)
    assert to_utc("2018/01/01 00:00:06", "%Y/%m/%d %H:%M:%S") == expected


@pytest.mark.parametrize("text", ["", " ", "NA", "?", "nan", "inf", "-inf", "abc"])
def test_parse_float_rejects_missing_and_non_finite(text):
    assert parse_float(text, missing=("?",)) is None


def test_parse_float_rejects_a_listed_sentinel():
    assert parse_float("-200", missing=("-200",)) is None


def test_parse_float_reads_a_number():
    assert parse_float(" 19.9884 ") == 19.9884

"""The data helpers moved out of the notebook (#134)."""

import functools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from joblib import Parallel, parallel_config

from guardian_layer.utils.dataset_config import get_dataset_settings
from research.shared import data
from research.shared.data import (
    get_readings_cache,
    read_key,
    reset_readings_cache,
    train_kinds,
)
from research.shared.paths import cache_root, research_root
from research.shared.report import frame_rows, markdown_table, rows_frame
from research.shared.settings import get_research_settings

baseline = json.loads(
    (research_root() / "tests/research/fixtures/baseline_134.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("name", list(baseline["read_keys"]))
def test_read_key_matches_snapshot(
    name: str, assert_same_ordered: Callable[[object, object], None]
) -> None:
    assert_same_ordered(
        read_key(name, get_dataset_settings()), baseline["read_keys"][name]
    )


def test_cache_root_honours_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path))
    assert cache_root() == tmp_path
    monkeypatch.delenv("GUARDIAN_DATA_DIR")
    assert cache_root() == Path.home() / ".cache" / "guardian_layer"


def test_research_root_holds_pyproject() -> None:
    assert (research_root() / "pyproject.toml").exists()


def test_long_settings_change_only_the_sampled_read_key() -> None:
    # the long settings change the read key of the sampled source only, so the
    # unsampled sources reuse their files
    settings = get_dataset_settings()
    long = settings.long_window(21600.0)
    assert read_key("bellinge", long) == read_key("bellinge", settings)
    assert read_key("array_of_things", long) != read_key("array_of_things", settings)
    assert "block_hours" not in read_key("bellinge", settings)


def test_readings_cache_is_one_object_until_reset() -> None:
    first = get_readings_cache()
    assert get_readings_cache() is first
    reset_readings_cache()
    assert get_readings_cache() is not first


def test_train_kinds_are_fault_then_fabricated_kinds() -> None:
    injection = get_dataset_settings().injection
    assert train_kinds() == (*injection.fault_kinds, *injection.fabricated_kinds)


def test_train_kinds_match_snapshot() -> None:
    assert list(train_kinds()) == baseline["constants"]["TRAIN_KINDS"]


# sources for the datasets table: "nab" is reported only; each name picks a fake row
FAKE_NAMES = ["intel_lab", "gone", "broken", "nab", "short", "wide"]
FAKE_LABELS = {"1": ["spike", "drift"], "no label": ["spoof"]}


def fake_dataset_row(
    name: str, method: str, seed: int, by_label: dict[str, list[str]]
) -> dict[str, str]:
    """A cheap dataset_row: missing, failing, short and long rows by name."""
    if name == "gone":
        raise FileNotFoundError(name)
    if name == "broken":
        raise ValueError("bad | row")
    cells = {"status": "ok", "method": method, "seed": str(seed)}
    if name in ("intel_lab", "wide"):
        cells |= {label: ",".join(kinds) for label, kinds in by_label.items()}
    return cells


def sequential_datasets_build(
    names: list[str], method: str, seed: int, by_label: dict[str, list[str]]
) -> pd.DataFrame:
    """datasets_build before it ran in parallel, copied as it was."""
    common = get_research_settings().common
    rows: dict[str, dict[str, str]] = {}
    for name in names:
        title = f"{name} (reported only)" if name in common.reported_only else name
        try:
            rows[title] = data.dataset_row(name, method, seed, by_label)
        except FileNotFoundError:
            rows[title] = {"status": "missing"}
        except ValueError as error:
            rows[title] = {"status": f"error: {error}".replace("|", "/")}
        print(f"{title}: " + ", ".join(f"{k} {v}" for k, v in rows[title].items()))
    columns = max(rows.values(), key=len)
    return rows_frame(
        {name: dict.fromkeys(columns, "") | row for name, row in rows.items()}
    )


def test_parallel_datasets_build_equals_the_sequential_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # threads: a monkeypatch does not reach loky's worker processes
    monkeypatch.setattr(data, "dataset_row", fake_dataset_row)
    expected = sequential_datasets_build(FAKE_NAMES, "haar", 2, FAKE_LABELS)
    expected_out = capsys.readouterr().out
    with parallel_config(backend="threading"):
        frame = data.datasets_build(FAKE_NAMES, "haar", 2, FAKE_LABELS)
    assert capsys.readouterr().out == expected_out
    pd.testing.assert_frame_equal(frame, expected)
    assert markdown_table(frame_rows(frame)) == markdown_table(frame_rows(expected))
    assert frame.loc["gone", "status"] == "missing"
    assert frame.loc["broken", "status"] == "error: bad / row"
    assert "nab (reported only)" in frame.index


def test_datasets_build_runs_datasets_workers_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_research_settings()
    assert settings.common.datasets_workers == 4
    small = settings.model_copy(
        update={"common": settings.common.model_copy(update={"datasets_workers": 2})}
    )
    monkeypatch.setattr(data, "get_research_settings", lambda: small)
    monkeypatch.setattr(data, "dataset_row", fake_dataset_row)
    jobs: list[int | None] = []
    monkeypatch.setattr(data, "Parallel", recording_parallel(jobs))
    data.datasets_build(FAKE_NAMES, "haar", 0, FAKE_LABELS)
    data.datasets_build(FAKE_NAMES[:1], "haar", 0, FAKE_LABELS)
    assert jobs == [2, 1]


def recording_parallel(jobs: list[int | None]) -> Callable[..., Parallel]:
    """A Parallel factory that notes each n_jobs and runs on threads."""
    return functools.partial(RecordingParallel, jobs)


class RecordingParallel(Parallel):
    def __init__(self, jobs: list[int | None], **kwargs: Any) -> None:
        jobs.append(kwargs.get("n_jobs"))
        super().__init__(**kwargs, backend="threading")


def test_datasets_build_runs_in_worker_processes() -> None:
    # the real dataset_row in loky workers: unconfigured sources read no data
    frame = data.datasets_build(["no_such_a", "no_such_b"], "haar", 0, FAKE_LABELS)
    assert frame_rows(frame) == {
        "no_such_a": {"status": "not configured"},
        "no_such_b": {"status": "not configured"},
    }

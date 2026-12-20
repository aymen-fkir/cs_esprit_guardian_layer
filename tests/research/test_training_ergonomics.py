"""Tests for clean-checkout model paths, baseline fallback, and live_reports cleanup
(#186)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root
from research.shared import evaluation, long_scoring, paths, short_window
from research.shared.settings import get_research_settings, reset_research_settings


class _DummyIntel:
    threshold = 0.5

    def score(self, features: np.ndarray) -> np.ndarray:
        return np.zeros(len(features), dtype=np.float64)


class _InlineParallel:
    seen_jobs: list[int] = []

    def __init__(self, n_jobs: int) -> None:
        self.seen_jobs.append(n_jobs)

    def __call__(self, calls: Any) -> list[Any]:
        return [fn(*args, **kwargs) for fn, args, kwargs in calls]


def _write_meta(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text("{}", encoding="utf-8")


def _write_research_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **updates: dict[str, Any]
) -> None:
    root = find_project_root()
    assert root is not None
    raw = yaml.safe_load(
        (root / "config" / "research.yaml").read_text(encoding="utf-8")
    )
    for section, values in updates.items():
        raw[section].update(values)
    cfg = tmp_path / "research.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_RESEARCH_CONFIG", str(cfg))
    reset_research_settings()


def _fake_live_part(name: str) -> tuple[np.ndarray, np.ndarray]:
    cols = len(short_window.base_keys())
    return np.ones((2, cols), dtype=np.float64), np.array([True, True])


def _boom_live_part(name: str) -> tuple[np.ndarray, np.ndarray]:
    raise RuntimeError(f"boom on {name}")


def _record_reset(calls: list[int]) -> None:
    calls.append(1)


def test_resolve_model_dir_handles_relative_absolute_and_tilde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    home = tmp_path / "home"
    outside = tmp_path / "outside" / "models"
    monkeypatch.setattr(paths, "research_root", lambda: repo)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    assert (
        paths.resolve_model_dir("models/short_window")
        == repo / "models" / "short_window"
    )
    assert paths.resolve_model_dir(str(outside)) == outside
    resolved_tilde = paths.resolve_model_dir(
        "~/.cache/guardian_layer/models_186/short_window"
    )
    assert (
        resolved_tilde
        == home / ".cache" / "guardian_layer" / "models_186" / "short_window"
    )
    assert not resolved_tilde.is_relative_to(repo)


def test_display_model_dir_formats_in_repo_and_out_of_repo_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "cache" / "models_186" / "short_window"
    monkeypatch.setattr(paths, "research_root", lambda: repo)

    assert (
        paths.display_model_dir(repo / "models" / "short_window")
        == "models/short_window"
    )
    assert paths.display_model_dir(outside) == outside.as_posix()


def test_default_model_dir_prefers_configured_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    configured = repo / "models" / "anomaly_baseline"
    shipped = (
        repo
        / "src"
        / "guardian_layer"
        / "ai"
        / "models_bin"
        / "anomaly_baseline-20261107T175827Z-1-001"
        / "anomaly_baseline"
    )
    _write_meta(configured)
    _write_meta(shipped)
    monkeypatch.setattr(paths, "research_root", lambda: repo)
    monkeypatch.setattr(evaluation, "research_root", lambda: repo)

    assert evaluation.default_model_dir() == configured


def test_default_model_dir_skips_incomplete_newer_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    bins = repo / "src" / "guardian_layer" / "ai" / "models_bin"
    older = bins / "anomaly_baseline-20260101T000000Z-1-001" / "anomaly_baseline"
    valid_latest = bins / "anomaly_baseline-20261107T175827Z-1-001" / "anomaly_baseline"
    incomplete_newer = (
        bins / "anomaly_baseline-20261231T235959Z-1-001" / "anomaly_baseline"
    )
    _write_meta(older)
    _write_meta(valid_latest)
    incomplete_newer.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(paths, "research_root", lambda: repo)
    monkeypatch.setattr(evaluation, "research_root", lambda: repo)

    assert evaluation.default_model_dir() == valid_latest


def test_default_model_dir_does_not_fallback_for_custom_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    shipped = (
        repo
        / "src"
        / "guardian_layer"
        / "ai"
        / "models_bin"
        / "anomaly_baseline-20261107T175827Z-1-001"
        / "anomaly_baseline"
    )
    _write_meta(shipped)
    monkeypatch.setattr(paths, "research_root", lambda: repo)
    monkeypatch.setattr(evaluation, "research_root", lambda: repo)
    _write_research_override(
        tmp_path, monkeypatch, common={"model_dir": "models/custom_missing"}
    )

    assert evaluation.default_model_dir() == repo / "models" / "custom_missing"


def test_default_model_dir_returns_configured_when_neither_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "research_root", lambda: repo)
    monkeypatch.setattr(evaluation, "research_root", lambda: repo)

    assert evaluation.default_model_dir() == repo / "models" / "anomaly_baseline"


def test_live_reports_resets_pool_when_parallel_including_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_research_override(tmp_path, monkeypatch, long_window={"long_workers": 2})
    _InlineParallel.seen_jobs = []
    monkeypatch.setattr(long_scoring, "Parallel", _InlineParallel)
    monkeypatch.setattr(long_scoring.BaselineModel, "load", lambda _p: _DummyIntel())
    monkeypatch.setattr(long_scoring, "live_part", _fake_live_part)
    resets: list[int] = []
    monkeypatch.setattr(long_scoring, "reset_chunk_pool", lambda: _record_reset(resets))

    runs = long_scoring.live_reports(("src_a", "src_b"))
    assert "Test 5, Intel-only on live 20 s windows" in runs
    assert _InlineParallel.seen_jobs == [2]
    assert len(resets) == 1

    monkeypatch.setattr(long_scoring, "live_part", _boom_live_part)
    with pytest.raises(RuntimeError, match="boom on"):
        long_scoring.live_reports(("src_a", "src_b"))
    assert _InlineParallel.seen_jobs == [2, 2]
    assert len(resets) == 2


def test_live_reports_skips_pool_reset_when_sequential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_research_override(tmp_path, monkeypatch, long_window={"long_workers": 2})
    _InlineParallel.seen_jobs = []
    monkeypatch.setattr(long_scoring, "Parallel", _InlineParallel)
    monkeypatch.setattr(long_scoring.BaselineModel, "load", lambda _p: _DummyIntel())
    monkeypatch.setattr(long_scoring, "live_part", _fake_live_part)
    resets: list[int] = []
    monkeypatch.setattr(long_scoring, "reset_chunk_pool", lambda: _record_reset(resets))

    long_scoring.live_reports(("src_a",))
    assert _InlineParallel.seen_jobs == [1]
    assert resets == []


def test_research_yaml_caps_long_workers_to_two() -> None:
    assert get_research_settings().long_window.long_workers == 2

"""ExportFetcher: download a validated export through MLflow and check its hash."""

from pathlib import Path

import pytest

from deploy.fakes import EXPORT_PATH, DeployRegistry, make_export
from guardian_layer.mlops.deploy.exceptions import ExportIntegrityError
from guardian_layer.mlops.deploy.pipeline.export import ExportFetcher
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.config import TritonExportSettings

REF = CandidateRef("short_window", "3")


@pytest.fixture
def registry(tmp_path: Path) -> DeployRegistry:
    registry = DeployRegistry()
    folder = make_export(tmp_path, "short_window", "3", [[0.1, 0.9], [0.8, 0.2]])
    registry.add_export("short_window", "3", folder)
    return registry


def fetcher(registry: DeployRegistry) -> ExportFetcher:
    return ExportFetcher(registry, TritonExportSettings())


def test_fetch_downloads_and_checks_sha(
    registry: DeployRegistry, tmp_path: Path
) -> None:
    export = fetcher(registry).fetch(REF, tmp_path / "dl")
    assert export.root == tmp_path / "dl" / EXPORT_PATH
    assert export.atol == 1e-05
    assert export.config_file("short_window").is_file()
    assert (export.version_dir("short_window", "3") / "model.ubj").is_file()
    assert export.sample_file().is_file()


def test_fetch_sha_mismatch_raises_before_returning(
    registry: DeployRegistry, tmp_path: Path
) -> None:
    registry.version_tags[("short_window", "3")]["triton_export_sha256"] = "0" * 64
    with pytest.raises(ExportIntegrityError, match="0{64}"):
        fetcher(registry).fetch(REF, tmp_path / "dl")


def test_fetch_missing_tags_raises_integrity_error(
    registry: DeployRegistry, tmp_path: Path
) -> None:
    del registry.version_tags[("short_window", "3")]["triton_export_sha256"]
    with pytest.raises(ExportIntegrityError, match="triton_export_sha256"):
        fetcher(registry).fetch(REF, tmp_path / "dl")


def test_fetch_without_a_path_tag_reads_the_old_export_root(
    registry: DeployRegistry, tmp_path: Path
) -> None:
    # exports validated before #144 wrote triton_export_path sit at the root
    # "triton"; #144's own reader falls back the same way (publish.py)
    del registry.version_tags[("short_window", "3")]["triton_export_path"]
    run = "run-short_window-3"
    registry.exports[(run, "triton")] = registry.exports.pop((run, EXPORT_PATH))
    export = fetcher(registry).fetch(REF, tmp_path / "dl")
    assert export.root == tmp_path / "dl" / "triton"
    assert export.sample_file().is_file()


def test_fetch_bad_atol_raises_integrity_error(
    registry: DeployRegistry, tmp_path: Path
) -> None:
    registry.version_tags[("short_window", "3")]["triton_export_atol"] = "nan"
    with pytest.raises(ExportIntegrityError, match="triton_export_atol"):
        fetcher(registry).fetch(REF, tmp_path / "dl")


def test_fetch_missing_sample_raises_integrity_error(tmp_path: Path) -> None:
    registry = DeployRegistry()
    folder = make_export(tmp_path, "short_window", "3", [[0.1, 0.9]])
    (folder / "expected" / "sample.parquet").unlink()
    registry.add_export("short_window", "3", folder)  # sha of the folder as logged
    with pytest.raises(ExportIntegrityError, match="sample.parquet"):
        fetcher(registry).fetch(REF, tmp_path / "dl")

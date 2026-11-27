from pathlib import Path

from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.parquet.__main__ import main
from guardian_layer.ai.datasets.parquet.manifest import read_manifest
from guardian_layer.utils.schema import LabeledReading

READINGS: list[LabeledReading] = []
ROOTS: list[str] = []  # the root each loader was built with


def fake_factory_load(factory: DatasetFactory, name: str) -> list[LabeledReading]:
    assert factory.settings is not None
    ROOTS.append(factory.settings.root)
    return READINGS


def test_export_then_cut_from_the_command_line(tmp_path, monkeypatch, make_readings):
    READINGS[:] = make_readings()
    monkeypatch.setattr(DatasetFactory, "load", fake_factory_load)
    full, shared = tmp_path / "full", tmp_path / "shared"
    raw = ["--raw", str(tmp_path / "raw")]
    assert main(["export", *raw, "--out", str(full), "--sources", "src"]) == 0
    assert main(["cut", "--full", str(full), "--out", str(shared)]) == 0
    assert list(read_manifest(full).sources) == ["src"]
    assert read_manifest(shared).sources["src"].rows == len(READINGS)


def test_export_reads_the_raw_folder_from_the_working_directory(
    tmp_path, monkeypatch, make_readings
):
    # datasets.root is the Parquet copy: the loaders read the --raw folder instead
    READINGS[:] = make_readings()
    ROOTS.clear()
    monkeypatch.setattr(DatasetFactory, "load", fake_factory_load)
    monkeypatch.chdir(tmp_path)
    assert main(["export", "--raw", "raw", "--out", "pq", "--sources", "src"]) == 0
    assert ROOTS == [str(Path(tmp_path, "raw").resolve())]

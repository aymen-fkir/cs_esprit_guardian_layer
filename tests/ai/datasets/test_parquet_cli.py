from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.parquet.__main__ import main
from guardian_layer.ai.datasets.parquet.manifest import read_manifest
from guardian_layer.utils.schema import LabeledReading

READINGS: list[LabeledReading] = []


def fake_factory_load(factory: DatasetFactory, name: str) -> list[LabeledReading]:
    return READINGS


def test_export_then_cut_from_the_command_line(tmp_path, monkeypatch, make_readings):
    READINGS[:] = make_readings()
    monkeypatch.setattr(DatasetFactory, "load", fake_factory_load)
    full, shared = tmp_path / "full", tmp_path / "shared"
    assert main(["export", "--out", str(full), "--sources", "src"]) == 0
    assert main(["cut", "--full", str(full), "--out", str(shared)]) == 0
    assert list(read_manifest(full).sources) == ["src"]
    assert read_manifest(shared).sources["src"].rows == len(READINGS)

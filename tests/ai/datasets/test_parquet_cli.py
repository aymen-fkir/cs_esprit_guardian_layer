from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.parquet.__main__ import main
from guardian_layer.ai.datasets.parquet.manifest import read_manifest
from guardian_layer.utils.helpers import find_project_root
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


def test_a_relative_path_is_under_the_project_root(
    tmp_path, monkeypatch, make_readings
):
    # as datasets.root, not the working directory: the docs' commands work anywhere
    READINGS[:] = make_readings()
    ROOTS.clear()
    monkeypatch.setattr(DatasetFactory, "load", fake_factory_load)
    monkeypatch.chdir(tmp_path)
    out = ["--out", str(tmp_path / "pq"), "--sources", "src"]
    assert main(["export", "--raw", "raw", *out]) == 0
    root = find_project_root()
    assert root is not None
    assert ROOTS == [str(root / "raw")]

import pytest
from pydantic import ValidationError

from guardian_layer.utils import dataset_config
from guardian_layer.utils.dataset_config import DatasetSettings, get_dataset_settings


def test_the_shipped_yaml_equals_the_class_defaults():
    # DatasetSettings() reads config/datasets.yaml; the field defaults are the classes
    loaded = DatasetSettings()
    for name, field in DatasetSettings.model_fields.items():
        assert getattr(loaded, name) == field.default, name


def test_init_arguments_beat_the_yaml():
    # loaders' tests build their own settings: those must win over the file
    assert DatasetSettings(root="/x").root == "/x"


def project(tmp_path, monkeypatch, text):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "datasets.yaml").write_bytes(text.encode())
    monkeypatch.setattr(dataset_config, "find_project_root", lambda: tmp_path)


def test_unknown_key_is_rejected(tmp_path, monkeypatch):
    project(tmp_path, monkeypatch, "nab:\n  foldr: x\n")
    with pytest.raises(ValidationError):
        DatasetSettings()


def test_yaml_is_read_as_utf8(tmp_path, monkeypatch):
    # Windows reads files in its own code page by default: "°" would become "Â°"
    project(tmp_path, monkeypatch, 'usgs:\n  parameters:\n    "1": [t, "°C"]\n')
    assert DatasetSettings().usgs.parameters["1"] == ("t", "°C")


def test_get_dataset_settings_is_cached():
    assert get_dataset_settings() is get_dataset_settings()

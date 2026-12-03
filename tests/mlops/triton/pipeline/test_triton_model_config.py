"""config.pbtxt and the JSON load config come from one dict (#144)."""

import json
from pathlib import Path

from guardian_layer.mlops.triton.pipeline.formats import XgboostUbj
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.utils.helpers import find_project_root


def golden() -> str:
    root = find_project_root()
    assert root is not None
    path: Path = root / "tests" / "mlops" / "triton" / "data" / "config_ubj.pbtxt"
    return path.read_text(encoding="utf-8")


def test_build_shapes() -> None:
    config = ModelConfigRenderer(1024).build("short_window", XgboostUbj(), 12, 4)
    assert config["name"] == "short_window"
    assert config["backend"] == "fil"
    assert config["input"][0]["dims"] == [12]
    assert config["input"][0]["data_type"] == "TYPE_FP32"
    assert config["output"][0]["dims"] == [4]
    assert config["max_batch_size"] == 1024
    assert config["default_model_filename"] == "model.ubj"
    assert config["parameters"]["model_type"] == {"string_value": "xgboost_ubj"}
    assert config["parameters"]["predict_proba"] == {"string_value": "true"}
    assert config["parameters"]["output_class"] == {"string_value": "true"}
    # FIL refuses the config without it once auto-complete is off (spike, 26.10)
    assert config["parameters"]["threshold"] == {"string_value": "0.5"}
    assert config["instance_group"] == [{"kind": "KIND_CPU"}]
    assert "dynamic_batching" in config


def test_json_is_the_dict() -> None:
    renderer = ModelConfigRenderer(1024)
    config = renderer.build("short_window", XgboostUbj(), 12, 4)
    assert json.loads(renderer.to_json(config)) == config


def test_pbtxt_matches_golden() -> None:
    renderer = ModelConfigRenderer(1024)
    config = renderer.build("short_window", XgboostUbj(), 12, 4)
    assert renderer.to_pbtxt(config) == golden()


def test_render_is_deterministic() -> None:
    renderer = ModelConfigRenderer(8)
    first = renderer.build("long_window", XgboostUbj(), 30, 5)
    second = renderer.build("long_window", XgboostUbj(), 30, 5)
    assert renderer.to_pbtxt(first) == renderer.to_pbtxt(second)
    assert renderer.to_json(first) == renderer.to_json(second)

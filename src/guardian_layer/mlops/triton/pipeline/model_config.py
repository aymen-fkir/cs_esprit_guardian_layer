"""Triton model configuration for an exported model (#144).

One dict in Triton's JSON `ModelConfig` shape is the source of truth. It is sent as
JSON in the validation load request and written as `config.pbtxt` for the model
repository #145 deploys, so both always describe the same model.
"""

import json
from typing import Any

from guardian_layer.mlops.triton.pipeline.formats import TritonFormat
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

INPUT_NAME = "input__0"  # names the FIL backend expects
OUTPUT_NAME = "output__0"


class ModelConfigRenderer:
    """Builds the config dict and renders it as JSON or protobuf text."""

    def __init__(self, max_batch_size: int) -> None:
        self.max_batch_size = max_batch_size

    def build(
        self, model_name: str, fmt: TritonFormat, num_feature: int, num_class: int
    ) -> dict[str, Any]:
        """FIL on CPU, FP32 features in, one probability per class out."""
        config: dict[str, Any] = {
            "name": model_name,
            "backend": "fil",
            "max_batch_size": self.max_batch_size,
            "default_model_filename": fmt.filename,
            "input": [
                {"name": INPUT_NAME, "data_type": "TYPE_FP32", "dims": [num_feature]}
            ],
            "output": [
                {"name": OUTPUT_NAME, "data_type": "TYPE_FP32", "dims": [num_class]}
            ],
            "instance_group": [{"kind": "KIND_CPU"}],
            "parameters": {
                "model_type": {"string_value": fmt.model_type},
                "output_class": {"string_value": "true"},
                "predict_proba": {"string_value": "true"},
                # required by FIL without auto-complete; unused with predict_proba
                "threshold": {"string_value": "0.5"},
            },
            "dynamic_batching": {},
        }
        logger.info(
            "Config for %s: %d features, %d classes, %s, max batch %d",
            model_name,
            num_feature,
            num_class,
            fmt.model_type,
            self.max_batch_size,
        )
        return config

    def to_json(self, config: dict[str, Any]) -> str:
        return json.dumps(config, sort_keys=True)

    def to_pbtxt(self, config: dict[str, Any]) -> str:
        """Protobuf text format; `parameters` is a map in JSON but repeated
        key/value entries in text, sorted by key so the bytes never change."""
        lines = [
            f'name: "{config["name"]}"',
            f'backend: "{config["backend"]}"',
            f"max_batch_size: {config['max_batch_size']}",
            f'default_model_filename: "{config["default_model_filename"]}"',
            *self.tensors("input", config["input"]),
            *self.tensors("output", config["output"]),
            "instance_group [",
            "  {",
            f"    kind: {config['instance_group'][0]['kind']}",
            "  }",
            "]",
            *self.parameters(config["parameters"]),
            "dynamic_batching { }",
        ]
        return "\n".join(lines) + "\n"

    def tensors(self, field: str, tensors: list[dict[str, Any]]) -> list[str]:
        lines = [f"{field} ["]
        for index, tensor in enumerate(tensors):
            dims = ", ".join(str(dim) for dim in tensor["dims"])
            closing = "  }," if index < len(tensors) - 1 else "  }"
            lines += [
                "  {",
                f'    name: "{tensor["name"]}"',
                f"    data_type: {tensor['data_type']}",
                f"    dims: [ {dims} ]",
                closing,
            ]
        return [*lines, "]"]

    def parameters(self, parameters: dict[str, dict[str, str]]) -> list[str]:
        keys = sorted(parameters)
        lines = ["parameters ["]
        for index, key in enumerate(keys):
            closing = "  }," if index < len(keys) - 1 else "  }"
            lines += [
                "  {",
                f'    key: "{key}"',
                f'    value: {{ string_value: "{parameters[key]["string_value"]}" }}',
                closing,
            ]
        return [*lines, "]"]

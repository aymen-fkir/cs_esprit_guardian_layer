"""Registry of model file formats Triton can serve (#144).

MLflow records how it saved an XGBoost model (`model_format` in the MLmodel file;
"ubj" by default since MLflow 3). Each entry maps that value to the Triton FIL
backend's `model_type` and the file name the export writes. A new framework or
format is one more class and one registry line, not an `if`.
"""

from abc import ABC, abstractmethod

from guardian_layer.mlops.triton.exceptions import UnsupportedModelFormatError


class TritonFormat(ABC):
    """How one saved model format is served by Triton."""

    @property
    @abstractmethod
    def model_type(self) -> str:
        """The FIL backend's `model_type` parameter."""

    @property
    @abstractmethod
    def extension(self) -> str:
        """File extension of the model file."""

    @property
    def filename(self) -> str:
        """Name under `<model>/<version>/`, as the issue's layout `model.<ext>`."""
        return f"model.{self.extension}"


class XgboostUbj(TritonFormat):
    """XGBoost's binary JSON (UBJSON), MLflow's default."""

    @property
    def model_type(self) -> str:
        return "xgboost_ubj"

    @property
    def extension(self) -> str:
        return "ubj"


class XgboostJson(TritonFormat):
    """XGBoost's text JSON, when the model was logged with model_format="json"."""

    @property
    def model_type(self) -> str:
        return "xgboost_json"

    @property
    def extension(self) -> str:
        return "json"


FORMAT_REGISTRY: dict[str, type[TritonFormat]] = {
    "ubj": XgboostUbj,
    "json": XgboostJson,
}


def triton_format(model_format: str) -> TritonFormat:
    """The Triton format for MLflow's `model_format` value."""
    try:
        return FORMAT_REGISTRY[model_format]()
    except KeyError:
        supported = ", ".join(sorted(FORMAT_REGISTRY))
        raise UnsupportedModelFormatError(
            f"model_format {model_format!r} has no Triton mapping (supported: "
            f"{supported})"
        ) from None

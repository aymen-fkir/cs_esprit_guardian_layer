"""Exceptions of the Triton export (#144)."""


class TritonExportError(RuntimeError):
    """An MLflow model version could not be exported to Triton (#144)."""


class ModelVersionNotFoundError(TritonExportError):
    """The registry has no such model name and version."""


class UnsupportedModelFormatError(TritonExportError):
    """The model file's format has no Triton backend mapping."""


class MissingMetaError(TritonExportError):
    """The version's run has no meta.json, so Flink would have no thresholds (#194)."""


class MissingDatasetError(TritonExportError):
    """The test data the export compares on cannot be found or read."""


class EmptyTestSplitError(TritonExportError):
    """The dataset has no `split == "test"` rows to validate on."""


class FeatureCountMismatchError(TritonExportError):
    """The dataset's feature columns do not match the model's input size."""


class TritonUnavailableError(TritonExportError):
    """The validation Triton did not answer, even after retries."""


class TritonLoadError(TritonExportError):
    """The validation Triton refused the request (bad config or model file)."""


class PredictionMismatchError(TritonExportError):
    """Triton's predictions differ from the MLflow model's beyond the tolerance."""


class MissingRunError(TritonExportError):
    """The model version names no usable MLflow run (run id or artifact URI)."""


class RetryableStatusError(TritonExportError):
    """Triton answered 429 or 5xx: the client retries the request (internal)."""

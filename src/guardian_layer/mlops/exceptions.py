"""Exceptions of the MLOps package."""


class SmokeTestError(RuntimeError):
    """The MLflow smoke test found the server not doing what #138 requires."""

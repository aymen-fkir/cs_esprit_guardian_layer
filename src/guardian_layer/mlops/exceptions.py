"""Exceptions of the MLOps package."""


class SmokeTestError(RuntimeError):
    """The MLflow smoke test found the server not doing what #138 requires."""


class NoProductionModelError(RuntimeError):
    """No version of a model holds the production alias, so nothing can label."""

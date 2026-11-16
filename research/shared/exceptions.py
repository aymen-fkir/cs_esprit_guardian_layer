"""Exceptions of the research code (#134)."""


class FrozenModelError(Exception):
    """The model directory already holds a trained model and overwrite was not asked."""

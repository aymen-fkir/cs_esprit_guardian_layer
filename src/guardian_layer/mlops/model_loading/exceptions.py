"""Exceptions of model loading."""


class ModelLoadingError(RuntimeError):
    """A registered model could not be loaded."""


class UnsupportedFlavorError(ModelLoadingError):
    """The model was not logged with a flavor that has a registered loader."""


class UnreadableModelError(ModelLoadingError):
    """The model library cannot read the model file."""

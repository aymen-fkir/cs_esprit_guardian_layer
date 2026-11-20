"""Exceptions of the research code."""


class FrozenModelError(Exception):
    """The model directory already holds a trained model and overwrite was not asked."""


class KindCoverageError(Exception):
    """A row set leaves a kind the model learns without any window."""


class NativeKeysError(Exception):
    """The native method's columns are not one contiguous run of the long keys."""


class NoSeedsError(Exception):
    """No injection seed was configured, so there is no model to write."""


class MissingMetadataError(Exception):
    """A grid reading carries no metadata."""

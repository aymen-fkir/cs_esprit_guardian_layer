"""Exceptions of the comparison gate (#142)."""


class GateError(RuntimeError):
    """Base class of every comparison-gate failure."""


class GateInputError(GateError):
    """A run, tag, metric or dataset the gate needs is missing or invalid."""


class InvalidTransitionError(GateError):
    """A status change the candidate lifecycle does not allow."""


class UnknownStatusError(GateError):
    """A model version has no approval status, or one the gate does not know."""


class DatasetMismatchError(GateError):
    """The downloaded dataset does not match the hash the training run logged."""


class ProductionScoringError(GateError):
    """The production model could not be rebuilt or scored on the candidate data."""


class NotificationError(GateError):
    """Reviewers could not be emailed."""

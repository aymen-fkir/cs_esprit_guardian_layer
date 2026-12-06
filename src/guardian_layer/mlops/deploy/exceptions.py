"""Errors of the Triton deploy (#145)."""


class DeployError(RuntimeError):
    """Base class: a deploy or reconciliation that could not go through."""


class DeployInputError(DeployError):
    """A model or environment the deploy does not serve."""


class DeployRefusedError(DeployError):
    """#142's lifecycle (or Triton's state) says this version may not be deployed."""


class ExportIntegrityError(DeployError):
    """The #144 export is missing, incomplete or not the one that was validated."""


class HealthCheckError(DeployError):
    """Triton loaded the version but does not answer as the export expects."""


class RollbackMismatchError(DeployError):
    """After a rollback, Triton does not serve what it served before the deploy."""


class BucketError(DeployError):
    """A Supabase Storage call failed for good (after retries, or permanently)."""


class ReconciliationError(DeployError):
    """Triton and the production alias disagree, or Triton could not be asked."""

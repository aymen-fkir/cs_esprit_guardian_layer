"""Types for the MLOps pipeline (#138)."""

from __future__ import annotations

from enum import StrEnum


class ApprovalStatus(StrEnum):
    """Values of a model version's approval tag in the MLflow registry.

    A new version starts as PENDING; a reviewer sets APPROVED or REJECTED in the
    MLflow UI, and later stages (#142 gate, #145 deploy) read it.
    """

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"

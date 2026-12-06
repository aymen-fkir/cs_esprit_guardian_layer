"""Types for the MLOps pipeline (#138)."""

from __future__ import annotations

from enum import StrEnum


class ApprovalStatus(StrEnum):
    """Values of a model version's approval tag in the MLflow registry.

    Registration sets UNCHECKED; the #142 comparison gate sets PENDING (eligible for
    review) or REJECTED; reviewers set APPROVED or REJECTED in the MLflow UI; the
    #142 expiry job sets EXPIRED on a PENDING candidate left undecided too long.
    DEPLOYABLE marks an APPROVED candidate whose Triton export is validated (#144);
    the deployment step (#145) sets DEPLOYED once it serves the version.
    """

    UNCHECKED = "unchecked"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    DEPLOYABLE = "deployable"
    DEPLOYED = "deployed"

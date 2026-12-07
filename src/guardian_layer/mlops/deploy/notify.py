"""The email alert a failed deploy sends (#145, spec §3.8)."""

from __future__ import annotations

from guardian_layer.mlops.deploy.client import Alerter
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

ALERT_SUBJECT = "[guardian-layer] deploy failed: {model} v{version} ({environment})"
NOTHING_CHANGED = "rollback: not needed, nothing served was changed"


def rollback_summary(version: str, resumed: bool, failed: list[str] | None) -> str:
    """The alert's rollback line; `failed` is None when nothing served had changed."""
    if resumed:  # an earlier run loaded it; this one leaves Triton alone
        summary = f"resumed: Triton serves v{version}, not rolled back"
        if failed:
            summary += f"; rollback failed at: {', '.join(failed)}"
        return summary
    if failed is None:
        return NOTHING_CHANGED
    if failed:
        return f"rollback failed at: {', '.join(failed)}"
    return "rollback: ok"


def send_deploy_alert(
    alerter: Alerter,
    ref: CandidateRef,
    environment: str,
    step: str,
    error: Exception,
    rollback: str,
) -> None:
    subject = ALERT_SUBJECT.format(
        model=ref.model_name, version=ref.version, environment=environment
    )
    text = "\n".join(
        [
            f"model: {ref.model_name}",
            f"version: v{ref.version}",
            f"environment: {environment}",
            f"failed step: {step}",
            f"error: {error!r}",
            rollback,
        ]
    )
    try:
        alerter.send_plain(subject, text)
    except Exception:  # never hides the deploy error
        logger.exception("Could not send the deploy alert for %s", ref.model_name)

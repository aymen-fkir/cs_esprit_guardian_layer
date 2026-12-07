from __future__ import annotations

import pytest

from deploy.fakes import FakeAlerter
from guardian_layer.mlops.deploy.notify import (
    NOTHING_CHANGED,
    rollback_summary,
    send_deploy_alert,
)
from guardian_layer.mlops.gate.utils.schema import CandidateRef

REF = CandidateRef("short_window", "3")


@pytest.mark.parametrize(
    ("resumed", "failed", "expected"),
    [
        (False, None, NOTHING_CHANGED),
        (False, [], "rollback: ok"),
        (
            False,
            ["unload", "verify Triton"],
            "rollback failed at: unload, verify Triton",
        ),
        (True, [], "resumed: Triton serves v3, not rolled back"),
        (
            True,
            ["restore aliases"],
            "resumed: Triton serves v3, not rolled back; "
            "rollback failed at: restore aliases",
        ),
    ],
)
def test_rollback_summary(
    resumed: bool, failed: list[str] | None, expected: str
) -> None:
    assert rollback_summary("3", resumed, failed) == expected


def test_alert_names_model_step_error_and_rollback() -> None:
    alerter = FakeAlerter()
    send_deploy_alert(
        alerter, REF, "staging", "health", ValueError("off"), "rollback: ok"
    )
    ((subject, text),) = alerter.sent
    assert subject == "[guardian-layer] deploy failed: short_window v3 (staging)"
    assert text.splitlines() == [
        "model: short_window",
        "version: v3",
        "environment: staging",
        "failed step: health",
        "error: ValueError('off')",
        "rollback: ok",
    ]


def test_a_failing_alert_never_raises() -> None:
    alerter = FakeAlerter(error=OSError("smtp down"))
    send_deploy_alert(alerter, REF, "staging", "load", ValueError("x"), NOTHING_CHANGED)
    assert alerter.sent == []

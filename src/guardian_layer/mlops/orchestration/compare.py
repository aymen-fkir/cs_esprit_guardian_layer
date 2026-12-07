"""Comparison-gate step for the training DAGs (#146)."""

from __future__ import annotations

from typing import Any

from guardian_layer.mlops.gate.gate import run_gate


def run_compare_gate(*, model_name: str, model_version: str) -> dict[str, Any]:
    """Run ``run_gate``; rejection is a returned status, not a failure."""
    status = run_gate(model_name, model_version)
    return {
        "model_name": model_name,
        "model_version": model_version,
        "approval_status": status.value,
    }

"""Automated comparison gate: candidate vs production model versions (#142)."""

from guardian_layer.mlops.gate.expiry import expire_stale_candidates
from guardian_layer.mlops.gate.gate import run_gate
from guardian_layer.mlops.gate.storage.lifecycle import can_approve, can_deploy

__all__ = ["can_approve", "can_deploy", "expire_stale_candidates", "run_gate"]

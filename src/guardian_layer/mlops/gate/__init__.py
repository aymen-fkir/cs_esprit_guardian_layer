"""Automated comparison gate: candidate vs production model versions (#142)."""

from guardian_layer.mlops.gate.expiry import expire_stale_candidates
from guardian_layer.mlops.gate.gate import run_gate

__all__ = ["expire_stale_candidates", "run_gate"]

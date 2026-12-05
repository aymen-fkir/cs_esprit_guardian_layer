"""Comparison artifacts logged on the candidate's run (#142)."""

from __future__ import annotations

import uuid

from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.schema import ComparisonResult, GateMetrics

COMPARISON_DIR = "comparison"
JSON_FILE = "comparison.json"
MARKDOWN_FILE = "comparison.md"


def attempt_folder() -> str:
    """A new folder per gate attempt: the artifact store (Supabase) is append-only,
    so a rerun after a crash could not rewrite the first attempt's files."""
    return f"{COMPARISON_DIR}/{uuid.uuid4().hex[:8]}"


def _metric(metrics: GateMetrics | None, name: str) -> str:
    return "-" if metrics is None else f"{getattr(metrics, name):.4f}"


def render_table(result: ComparisonResult) -> str:
    production = result.production_version or "none (first model)"
    lines = [
        f"## {result.candidate.model_name} v{result.candidate.version} "
        f"vs production {production}",
        "",
        "| rule | candidate | production | limit | result |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {rule.rule} | {_metric(result.candidate_metrics, rule.rule)} | "
        f"{_metric(result.production_metrics, rule.rule)} | {rule.limit:.4f} | "
        f"{'pass' if rule.passed else 'fail'} |"
        for rule in result.rules
    ]
    lines += ["", f"**Verdict:** {'pass' if result.passed else 'fail'}"]
    if result.rejection_reason:
        lines.append(f"**Reason:** {result.rejection_reason}")
    if result.production_note:
        lines.append(f"**Note:** {result.production_note}")
    return "\n".join(lines) + "\n"


def log_comparison(
    client: RegistryClient, run_id: str, result: ComparisonResult, folder: str
) -> None:
    client.log_dict(run_id, result.to_dict(), f"{folder}/{JSON_FILE}")
    client.log_text(run_id, render_table(result), f"{folder}/{MARKDOWN_FILE}")

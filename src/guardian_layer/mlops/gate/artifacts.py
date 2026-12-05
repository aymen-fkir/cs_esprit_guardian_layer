"""Comparison artifacts logged on the candidate's run (#142)."""

from __future__ import annotations

from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.schema import ComparisonResult, GateMetrics

JSON_PATH = "comparison/comparison.json"
MARKDOWN_PATH = "comparison/comparison.md"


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
    client: RegistryClient, run_id: str, result: ComparisonResult
) -> None:
    client.log_dict(run_id, result.to_dict(), JSON_PATH)
    client.log_text(run_id, render_table(result), MARKDOWN_PATH)

"""The comparison.md body: candidate vs production per rule (#142)."""

from __future__ import annotations

from guardian_layer.mlops.gate.utils.schema import ComparisonResult, GateMetrics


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

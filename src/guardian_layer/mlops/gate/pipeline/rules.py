"""Comparison rules of the gate (#142): one function per metric, in a registry.

Each rule compares against production when there is one, and against the absolute
first-model limits from config otherwise. Limits are inclusive.
"""

from __future__ import annotations

from collections.abc import Callable

from guardian_layer.mlops.gate.utils.schema import RuleContext, RuleResult

Rule = Callable[[RuleContext], RuleResult]


def _at_least(rule: str, value: float, limit: float) -> RuleResult:
    passed = value >= limit
    sign = ">=" if passed else "<"
    return RuleResult(
        rule, passed, value, limit, f"{rule} {value:.4f} {sign} limit {limit:.4f}"
    )


def _at_most(rule: str, value: float, limit: float) -> RuleResult:
    passed = value <= limit
    sign = "<=" if passed else ">"
    return RuleResult(
        rule, passed, value, limit, f"{rule} {value:.4f} {sign} limit {limit:.4f}"
    )


def f1_rule(ctx: RuleContext) -> RuleResult:
    limits = ctx.thresholds
    if ctx.production is None:
        limit = limits.first_model_min_f1
    else:
        limit = ctx.production.f1_macro - limits.max_f1_drop
    return _at_least("f1_macro", ctx.candidate.f1_macro, limit)


def fpr_rule(ctx: RuleContext) -> RuleResult:
    limits = ctx.thresholds
    if ctx.production is None:
        limit = limits.first_model_max_fpr
    else:
        limit = ctx.production.fpr + limits.max_fpr_rise
    return _at_most("fpr", ctx.candidate.fpr, limit)


def size_rule(ctx: RuleContext) -> RuleResult:
    limits = ctx.thresholds
    if ctx.production is None:
        limit = limits.first_model_max_size_mb
    else:
        limit = ctx.production.model_size_mb * limits.max_size_ratio
    return _at_most("model_size_mb", ctx.candidate.model_size_mb, limit)


RULE_REGISTRY: dict[str, Rule] = {
    "f1_macro": f1_rule,
    "fpr": fpr_rule,
    "model_size_mb": size_rule,
}


def evaluate(ctx: RuleContext) -> tuple[RuleResult, ...]:
    """Run every rule, even after one fails, so a rejection lists all reasons."""
    return tuple(rule(ctx) for rule in RULE_REGISTRY.values())

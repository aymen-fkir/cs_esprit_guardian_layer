"""Types shared by the comparison gate (#142)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, FiniteFloat

from guardian_layer.mlops.gate.exceptions import GateInputError
from guardian_layer.utils.config import (
    ComparisonGateSettings,
    MLflowSettings,
    TritonExportSettings,
)

if TYPE_CHECKING:  # runtime imports would be circular: these modules import schema
    from guardian_layer.mlops.gate.client import RegistryClient
    from guardian_layer.mlops.gate.notify import EmailNotifier
    from guardian_layer.mlops.gate.pipeline.scoring import ProductionScorer
    from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle


class GateMetrics(BaseModel):
    """The three metrics the gate compares; validates values read from MLflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    f1_macro: FiniteFloat
    fpr: FiniteFloat
    model_size_mb: FiniteFloat


@dataclass(frozen=True, slots=True)
class GateThresholds:
    max_f1_drop: float
    max_fpr_rise: float
    max_size_ratio: float
    first_model_min_f1: float
    first_model_max_fpr: float
    first_model_max_size_mb: float

    @classmethod
    def from_settings(cls, settings: ComparisonGateSettings) -> GateThresholds:
        return cls(
            max_f1_drop=settings.max_f1_drop,
            max_fpr_rise=settings.max_fpr_rise,
            max_size_ratio=settings.max_size_ratio,
            first_model_min_f1=settings.first_model_min_f1,
            first_model_max_fpr=settings.first_model_max_fpr,
            first_model_max_size_mb=settings.first_model_max_size_mb,
        )


@dataclass(frozen=True, slots=True)
class RuleContext:
    """Input of every rule; `production` is None for the first model."""

    candidate: GateMetrics
    production: GateMetrics | None
    thresholds: GateThresholds


@dataclass(frozen=True, slots=True)
class RuleResult:
    rule: str
    passed: bool
    value: float
    limit: float
    message: str


@dataclass(frozen=True, slots=True)
class CandidateRef:
    model_name: str
    version: str

    def __post_init__(self) -> None:
        # the DAG passes these in; MLflow versions are positive whole numbers
        version_ok = self.version.isascii() and self.version.isdigit()
        if not self.model_name or not version_ok or int(self.version) < 1:
            raise GateInputError(f"bad model ref {self.model_name!r} v{self.version!r}")


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    candidate: CandidateRef
    production_version: str | None
    candidate_metrics: GateMetrics
    production_metrics: GateMetrics | None
    thresholds: GateThresholds
    rules: tuple[RuleResult, ...]
    # set when production could not be rescored and its logged metrics were used

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.rules)

    @property
    def rejection_reason(self) -> str:
        return "; ".join(result.message for result in self.rules if not result.passed)

    def to_dict(self) -> dict[str, object]:
        """JSON-ready form, logged as comparison.json on the candidate run."""
        return {
            "model_name": self.candidate.model_name,
            "version": self.candidate.version,
            "verdict": "pass" if self.passed else "fail",
            "production_version": self.production_version,
            "candidate_metrics": self.candidate_metrics.model_dump(),
            "production_metrics": (
                None
                if self.production_metrics is None
                else self.production_metrics.model_dump()
            ),
            "thresholds": {
                name: getattr(self.thresholds, name)
                for name in GateThresholds.__slots__
            },
            "rules": [
                {
                    "rule": result.rule,
                    "passed": result.passed,
                    "value": result.value,
                    "limit": result.limit,
                    "message": result.message,
                }
                for result in self.rules
            ],
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True, slots=True)
class Eligibility:
    """Answer of the eligibility check #143 and #145 call before approving/deploying."""

    eligible: bool
    reason: str


@dataclass(frozen=True, slots=True)
class LifecycleTags:
    approval_tag: str
    candidate_alias: str
    rejection_reason_tag: str
    pending_since_tag: str
    export_tag: str

    @classmethod
    def from_settings(
        cls,
        mlflow: MLflowSettings,
        gate: ComparisonGateSettings,
        triton: TritonExportSettings,
    ) -> LifecycleTags:
        return cls(
            approval_tag=mlflow.approval_tag,
            candidate_alias=gate.candidate_alias,
            rejection_reason_tag=gate.rejection_reason_tag,
            pending_since_tag=gate.pending_since_tag,
            export_tag=triton.export_tag,
        )


@dataclass(frozen=True, slots=True)
class GateDependencies:
    client: RegistryClient
    lifecycle: CandidateLifecycle
    scorer: ProductionScorer
    notifier: EmailNotifier
    thresholds: GateThresholds
    production_alias: str
    candidate_alias: str
    notified_tag: str
    superseded_by_tag: str
    comparison_path_tag: str
    ui_url: str


@dataclass(frozen=True, slots=True)
class CandidateRun:
    run_id: str
    metrics: GateMetrics
    dataset_uri: str
    dataset_hash: str


@dataclass(frozen=True, slots=True)
class ProductionSide:
    version: str | None
    metrics: GateMetrics | None

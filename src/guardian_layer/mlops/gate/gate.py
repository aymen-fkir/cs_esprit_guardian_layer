"""Comparison gate orchestrator (#142): unchecked -> pending (candidate) or rejected."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.gate.artifacts import (
    MARKDOWN_FILE,
    attempt_folder,
    log_comparison,
    render_table,
)
from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.exceptions import GateInputError, ProductionScoringError
from guardian_layer.mlops.gate.lifecycle import CandidateLifecycle, LifecycleTags
from guardian_layer.mlops.gate.notify import (
    EmailNotifier,
    load_email_notifier,
    review_link,
)
from guardian_layer.mlops.gate.rules import evaluate
from guardian_layer.mlops.gate.schema import (
    CandidateRef,
    ComparisonResult,
    GateMetrics,
    GateThresholds,
    RuleContext,
)
from guardian_layer.mlops.gate.scoring import ProductionScorer, logged_metrics
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.training.datasets.cache import cache_root
from guardian_layer.training.datasets.client import create_s3_client
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

DATASET_URI_TAG = "dataset_uri"
DATASET_HASH_TAG = "dataset_hash"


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
    note: str


class ComparisonGate:
    def __init__(self, deps: GateDependencies) -> None:
        self._deps = deps

    def run(self, ref: CandidateRef, now: datetime) -> ApprovalStatus:
        status = self._deps.lifecycle.status(ref)
        if status is ApprovalStatus.PENDING and not self._was_notified(ref):
            # a previous run passed but crashed before the email went out
            self._notify(ref, self._stored_table(ref), now)
            return status
        if status is not ApprovalStatus.UNCHECKED:
            return status
        candidate = self._candidate_run(ref)
        production = self._production(ref, candidate)
        result = self._compare(ref, candidate, production)
        self._log(ref, candidate.run_id, result)
        if not result.passed:
            self._deps.lifecycle.reject(ref, result.rejection_reason)
            return ApprovalStatus.REJECTED
        self._retire_old_candidate(ref)
        self._deps.lifecycle.promote(ref, now)
        self._notify(ref, render_table(result), now)
        return ApprovalStatus.PENDING

    def _tags(self, ref: CandidateRef) -> dict[str, str]:
        return dict(
            self._deps.client.get_model_version(ref.model_name, ref.version).tags
        )

    def _was_notified(self, ref: CandidateRef) -> bool:
        return self._deps.notified_tag in self._tags(ref)

    def _candidate_run(self, ref: CandidateRef) -> CandidateRun:
        run_id = self._deps.client.get_model_version(ref.model_name, ref.version).run_id
        metrics = logged_metrics(self._deps.client, run_id)
        tags = self._deps.client.get_run(run_id).data.tags
        missing = [
            tag for tag in (DATASET_URI_TAG, DATASET_HASH_TAG) if not tags.get(tag)
        ]
        if missing:
            raise GateInputError(f"run {run_id} has no {missing} tags")
        return CandidateRun(
            run_id, metrics, tags[DATASET_URI_TAG], tags[DATASET_HASH_TAG]
        )

    def _production(self, ref: CandidateRef, candidate: CandidateRun) -> ProductionSide:
        version = self._deps.lifecycle.holder(
            ref.model_name, self._deps.production_alias
        )
        if version is None or version == ref.version:
            return ProductionSide(None, None, "")
        production = CandidateRef(ref.model_name, version)
        try:
            metrics = self._deps.scorer.metrics(
                production, candidate.dataset_uri, candidate.dataset_hash
            )
        except ProductionScoringError as error:
            run_id = self._deps.client.get_model_version(ref.model_name, version).run_id
            note = f"production rescoring failed: {error}; compared logged metrics"
            return ProductionSide(
                version, logged_metrics(self._deps.client, run_id), note
            )
        return ProductionSide(version, metrics, "")

    def _compare(
        self, ref: CandidateRef, candidate: CandidateRun, production: ProductionSide
    ) -> ComparisonResult:
        context = RuleContext(
            candidate.metrics, production.metrics, self._deps.thresholds
        )
        return ComparisonResult(
            candidate=ref,
            production_version=production.version,
            candidate_metrics=candidate.metrics,
            production_metrics=production.metrics,
            thresholds=self._deps.thresholds,
            rules=evaluate(context),
            production_note=production.note,
        )

    def _log(self, ref: CandidateRef, run_id: str, result: ComparisonResult) -> None:
        folder = attempt_folder()
        log_comparison(self._deps.client, run_id, result, folder)
        # set before the status moves, so a resend can always find this attempt
        self._deps.client.set_model_version_tag(
            ref.model_name, ref.version, self._deps.comparison_path_tag, folder
        )

    def _stored_table(self, ref: CandidateRef) -> str:
        """comparison.md the passing run logged, so a resend shows the same verdict."""
        version = self._deps.client.get_model_version(ref.model_name, ref.version)
        folder = dict(version.tags).get(self._deps.comparison_path_tag)
        if folder is None:
            raise GateInputError(
                f"{ref.model_name} v{ref.version} has no "
                f"{self._deps.comparison_path_tag} tag to resend from"
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = self._deps.client.download_artifacts(
                version.run_id, f"{folder}/{MARKDOWN_FILE}", tmp
            )
            return Path(path).read_text(encoding="utf-8")

    def _retire_old_candidate(self, ref: CandidateRef) -> None:
        lifecycle = self._deps.lifecycle
        old = lifecycle.holder(ref.model_name, self._deps.candidate_alias)
        if old is None or old == ref.version:
            return
        old_ref = CandidateRef(ref.model_name, old)
        status = lifecycle.status(old_ref)
        if status is ApprovalStatus.PENDING:
            lifecycle.expire(old_ref, "superseded")
        elif status is ApprovalStatus.APPROVED:
            # stays approved but loses the alias in promote(): tell reviewers why
            self._deps.client.set_model_version_tag(
                old_ref.model_name,
                old_ref.version,
                self._deps.superseded_by_tag,
                ref.version,
            )

    def _notify(self, ref: CandidateRef, table: str, now: datetime) -> None:
        self._deps.notifier.send_candidate_ready(
            ref, table, review_link(self._deps.ui_url, ref)
        )
        self._deps.client.set_model_version_tag(
            ref.model_name, ref.version, self._deps.notified_tag, now.isoformat()
        )


def run_gate(model_name: str, version: str) -> ApprovalStatus:
    """Entry point for the training DAGs (#146): an Airflow task in the training
    image calls this; a rejection is a returned status, not a failed task."""
    # the task runs with working_dir=/app, where secrets/ and config/ are mounted
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("no project root above the current directory")
    configure_mlflow_authentication(root)
    settings = get_settings()
    gate = settings.comparison_gate
    client = MlflowClient()
    deps = GateDependencies(
        client=client,
        lifecycle=CandidateLifecycle(
            client, LifecycleTags.from_settings(settings.mlflow, gate)
        ),
        scorer=ProductionScorer(
            client, create_s3_client(load_s3_settings(root)), cache_root() / "gate"
        ),
        notifier=load_email_notifier(root, gate),
        thresholds=GateThresholds.from_settings(gate),
        production_alias=gate.production_alias,
        candidate_alias=gate.candidate_alias,
        notified_tag=gate.notified_tag,
        superseded_by_tag=gate.superseded_by_tag,
        comparison_path_tag=gate.comparison_path_tag,
        ui_url=gate.mlflow_ui_url,
    )
    return ComparisonGate(deps).run(
        CandidateRef(model_name, version), datetime.now(UTC)
    )

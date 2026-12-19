"""Comparison gate orchestrator (#142): unchecked -> pending (candidate) or rejected."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.gate.exceptions import GateInputError
from guardian_layer.mlops.gate.notify import (
    load_email_notifier,
)
from guardian_layer.mlops.gate.pipeline.report import render_table
from guardian_layer.mlops.gate.pipeline.rules import evaluate
from guardian_layer.mlops.gate.pipeline.scoring import ProductionScorer, logged_metrics
from guardian_layer.mlops.gate.storage.artifacts import (
    MARKDOWN_FILE,
    attempt_folder,
    log_comparison,
)
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.helpers import review_link, run_id_of
from guardian_layer.mlops.gate.utils.schema import (
    CandidateRef,
    CandidateRun,
    ComparisonResult,
    GateDependencies,
    GateThresholds,
    LifecycleTags,
    ProductionSide,
    RuleContext,
)
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.training.datasets.cache import cache_root
from guardian_layer.training.datasets.client import create_s3_client
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

# an old candidate with one of these statuses is tagged, not expired, when replaced
SUPERSEDED_KEEP_STATUS = frozenset({ApprovalStatus.APPROVED, ApprovalStatus.DEPLOYABLE})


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
        old = self._deps.lifecycle.holder(ref.model_name, self._deps.candidate_alias)
        # promote first: if it fails, the old candidate still holds the alias; if
        # retiring then fails, expiry's tag search still finds the old pending one
        self._deps.lifecycle.promote(ref, now)
        self._retire_old_candidate(ref, old)
        self._notify(ref, render_table(result), now)
        return ApprovalStatus.PENDING

    def _tags(self, ref: CandidateRef) -> dict[str, str]:
        return dict(
            self._deps.client.get_model_version(ref.model_name, ref.version).tags
        )

    def _was_notified(self, ref: CandidateRef) -> bool:
        return self._deps.notified_tag in self._tags(ref)

    def _candidate_run(self, ref: CandidateRef) -> CandidateRun:
        run_id = run_id_of(self._deps.client, ref)
        metrics = logged_metrics(self._deps.client, run_id)
        tags = self._deps.client.get_run(run_id).data.tags
        uri_tag, hash_tag = self._deps.dataset_uri_tag, self._deps.dataset_hash_tag
        missing = [tag for tag in (uri_tag, hash_tag) if not tags.get(tag)]
        if missing:
            raise GateInputError(f"run {run_id} has no {missing} tags")
        return CandidateRun(run_id, metrics, tags[uri_tag], tags[hash_tag])

    def _production(self, ref: CandidateRef, candidate: CandidateRun) -> ProductionSide:
        version = self._deps.lifecycle.holder(
            ref.model_name, self._deps.production_alias
        )
        if version is None or version == ref.version:
            return ProductionSide(None, None)
        # ProductionScoringError propagates: the task fails and the version stays
        # unchecked, so a rerun starts clean
        metrics = self._deps.scorer.metrics(
            CandidateRef(ref.model_name, version),
            candidate.dataset_uri,
            candidate.dataset_hash,
        )
        return ProductionSide(version, metrics)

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
                run_id_of(self._deps.client, ref), f"{folder}/{MARKDOWN_FILE}", tmp
            )
            return Path(path).read_text(encoding="utf-8")

    def _retire_old_candidate(self, ref: CandidateRef, old: str | None) -> None:
        lifecycle = self._deps.lifecycle
        if old is None or old == ref.version:
            return
        old_ref = CandidateRef(ref.model_name, old)
        status = lifecycle.status(old_ref)
        if status is ApprovalStatus.PENDING:
            lifecycle.expire(old_ref, "superseded")
        elif status in SUPERSEDED_KEEP_STATUS:
            # kept its status but lost the alias in promote(): tell reviewers why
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
            client,
            LifecycleTags.from_settings(settings.mlflow, gate, settings.triton_export),
        ),
        scorer=ProductionScorer(
            client,
            create_s3_client(load_s3_settings(root)),
            cache_root() / "gate",
            gate.rescore_attempts,
            settings.inference.meta_file,
        ),
        notifier=load_email_notifier(root, gate),
        thresholds=GateThresholds.from_settings(gate),
        production_alias=gate.production_alias,
        candidate_alias=gate.candidate_alias,
        notified_tag=gate.notified_tag,
        superseded_by_tag=gate.superseded_by_tag,
        comparison_path_tag=gate.comparison_path_tag,
        dataset_uri_tag=settings.mlflow.dataset_uri_tag,
        dataset_hash_tag=settings.mlflow.dataset_hash_tag,
        ui_url=gate.mlflow_ui_url,
    )
    return ComparisonGate(deps).run(
        CandidateRef(model_name, version), datetime.now(UTC)
    )

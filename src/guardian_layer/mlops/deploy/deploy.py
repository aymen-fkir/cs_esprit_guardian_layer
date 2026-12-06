"""Deploy one approved version to one Triton environment (#145, spec §3.4-3.5).

Steps 1-5 change nothing served. From the staging on (6-9), a failure runs the
rollback, which undoes only what this run changed, then the original error is
raised again so the Airflow task fails. Every failure emails an alert.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.deploy.client import Alerter
from guardian_layer.mlops.deploy.exceptions import (
    DeployRefusedError,
    RollbackMismatchError,
)
from guardian_layer.mlops.deploy.pipeline.export import ExportFetcher
from guardian_layer.mlops.deploy.pipeline.health import HealthChecker
from guardian_layer.mlops.deploy.pipeline.repository import RepositoryVolume
from guardian_layer.mlops.deploy.storage.aliases import AliasManager
from guardian_layer.mlops.deploy.storage.buckets import connect_buckets
from guardian_layer.mlops.deploy.utils.helpers import project_root, ready_versions
from guardian_layer.mlops.deploy.utils.schema import (
    AliasSnapshot,
    DeployDependencies,
    DeployOutcome,
    DeployResult,
    DeployTarget,
    FetchedExport,
    Progress,
)
from guardian_layer.mlops.gate.exceptions import UnknownStatusError
from guardian_layer.mlops.gate.notify import load_email_notifier
from guardian_layer.mlops.gate.storage.lifecycle import (
    CandidateLifecycle,
    load_lifecycle,
)
from guardian_layer.mlops.gate.utils.schema import CandidateRef, LifecycleTags
from guardian_layer.mlops.triton.client import triton_client
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.utils.config import Settings, SupabaseApiSettings, get_settings
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

ALERT_SUBJECT = "[guardian-layer] deploy failed: {model} v{version} ({environment})"
NOTHING_CHANGED = "rollback: not needed, nothing served was changed"


class ModelDeployer:
    def __init__(self, deps: DeployDependencies) -> None:
        self.deps = deps

    def deploy(self, ref: CandidateRef, target: DeployTarget) -> DeployResult:
        target.require(ref.model_name)  # a bad DAG param: Airflow shows it, no alert
        progress = Progress()
        try:
            return self._run(ref, target, progress)
        except Exception as error:
            failed = self._roll_back(ref, progress)
            self._alert(ref, target, progress, error, failed)
            raise

    def _step(
        self, ref: CandidateRef, target: DeployTarget, progress: Progress, step: str
    ) -> None:
        progress.step = step
        logger.info(
            "Deploy step %s",
            step,
            model=ref.model_name,
            version=ref.version,
            environment=target.environment,
            step=step,
        )

    def _already_deployed(self, ref: CandidateRef) -> bool:
        try:
            return self.deps.lifecycle.status(ref) is ApprovalStatus.DEPLOYED
        except UnknownStatusError:
            return False  # deploy_check refuses it and says why

    def _run(
        self, ref: CandidateRef, target: DeployTarget, progress: Progress
    ) -> DeployResult:
        deps, name, version = self.deps, ref.model_name, ref.version
        self._step(ref, target, progress, "check")
        if self._already_deployed(ref):
            logger.info("%s v%s is already deployed: nothing to do", name, version)
            return DeployResult(
                name, version, target.environment, None, DeployOutcome.SKIPPED
            )
        eligibility = deps.lifecycle.deploy_check(ref)
        if not eligibility.eligible:
            raise DeployRefusedError(
                f"{name} v{version} cannot be deployed: {eligibility.reason}"
            )

        self._step(ref, target, progress, "snapshot")
        served = ready_versions(deps.triton.repository_index(), name)
        if len(served) > 1:
            raise DeployRefusedError(
                f"{name}: Triton serves {served}, at most one READY version expected"
            )
        snapshot = deps.aliases.snapshot(name, served[0] if served else None)
        progress.snapshot = snapshot

        with tempfile.TemporaryDirectory(
            prefix="deploy-", ignore_cleanup_errors=True
        ) as tmp:
            self._step(ref, target, progress, "fetch")
            export = deps.fetcher.fetch(ref, Path(tmp) / "export")
            if snapshot.served_version == version:
                # a run killed after the load: Triton already has the new version
                logger.info("Triton already serves %s v%s: resuming", name, version)
                progress.resumed = True
            else:
                self._upload(ref, target, progress, export, snapshot)
                self._stage_and_load(ref, target, progress, snapshot)

            self._step(ref, target, progress, "health")
            deps.health.check(name, version, export)

            self._step(ref, target, progress, "aliases")
            progress.aliases_started = True
            deps.aliases.promote(ref, snapshot)
            deps.lifecycle.mark_deployed(ref)  # the status tag is written last

        self._tidy(ref, target, progress)
        previous = (
            snapshot.production if snapshot.production != version else snapshot.previous
        )
        logger.info("Deployed %s v%s to %s", name, version, target.environment)
        return DeployResult(
            name, version, target.environment, previous, DeployOutcome.DEPLOYED
        )

    def _upload(
        self,
        ref: CandidateRef,
        target: DeployTarget,
        progress: Progress,
        export: FetchedExport,
        snapshot: AliasSnapshot,
    ) -> None:
        deps, name, version = self.deps, ref.model_name, ref.version
        folder = f"{target.bucket_prefix}{name}/"
        served = snapshot.served_version
        if served is not None:
            self._step(ref, target, progress, "backup")
            deps.buckets.upload_files(
                deps.settings.backup_bucket,
                f"{folder}{served}/",
                deps.volume.served_files(name, served),
            )
        self._step(ref, target, progress, "upload")
        model_files = sorted(
            p for p in export.version_dir(name, version).iterdir() if p.is_file()
        )
        deps.buckets.upload_files(
            deps.settings.models_bucket,
            f"{folder}{version}/",
            [export.config_file(name), *model_files],
        )

    def _stage_and_load(
        self,
        ref: CandidateRef,
        target: DeployTarget,
        progress: Progress,
        snapshot: AliasSnapshot,
    ) -> None:
        deps, name, version = self.deps, ref.model_name, ref.version
        self._step(ref, target, progress, "stage")
        progress.model_existed = deps.volume.has_model(name)
        progress.volume_touched = True
        deps.volume.clean(name, snapshot.served_version, version)
        staged = deps.volume.staging_dir(name)
        deps.buckets.download_folder(
            deps.settings.models_bucket,
            f"{target.bucket_prefix}{name}/{version}/",
            staged,
        )
        deps.volume.swap_in(name, version, staged)

        self._step(ref, target, progress, "load")
        deps.triton.load_from_repository(name)
        deps.triton.wait_version_ready(name, version)

    def _tidy(
        self, ref: CandidateRef, target: DeployTarget, progress: Progress
    ) -> None:
        """After `deployed`: a failure here must not roll anything back."""
        self._step(ref, target, progress, "tidy")
        try:
            self.deps.volume.tidy(ref.model_name)
        except OSError:
            logger.exception(
                "Could not tidy %s; the next deploy cleans it", ref.model_name
            )

    def _reload(self, name: str, version: str) -> None:
        self.deps.triton.load_from_repository(name)
        self.deps.triton.wait_version_ready(name, version)

    def _verify_served(self, name: str, served: str | None) -> None:
        """The unload swallows its errors: ask Triton what it serves now."""
        found = ready_versions(self.deps.triton.repository_index(), name)
        expected = [served] if served is not None else []
        if found != expected:
            raise RollbackMismatchError(
                f"{name}: Triton serves {found}, expected {expected}"
            )

    def _attempt(
        self,
        ref: CandidateRef,
        failed: list[str],
        step: str,
        action: Callable[[], None],
    ) -> None:
        """One rollback step: every step runs, and the original error wins."""
        try:
            action()
        except Exception:
            logger.exception(
                "Rollback step %r failed for %s v%s", step, ref.model_name, ref.version
            )
            failed.append(step)

    def _roll_back(self, ref: CandidateRef, progress: Progress) -> list[str] | None:
        """None when nothing served had changed; else the rollback steps that failed."""
        snapshot = progress.snapshot
        if snapshot is None or not (
            progress.volume_touched or progress.aliases_started
        ):
            return None
        deps, name = self.deps, ref.model_name
        failed: list[str] = []
        served = snapshot.served_version
        if progress.volume_touched:
            first_deploy = not progress.model_existed
            self._attempt(
                ref,
                failed,
                "restore volume",
                partial(deps.volume.roll_back, name, ref.version, first_deploy),
            )
            if served is None:
                self._attempt(ref, failed, "unload", partial(deps.triton.unload, name))
            else:
                self._attempt(
                    ref,
                    failed,
                    f"reload v{served}",
                    partial(self._reload, name, served),
                )
            self._attempt(
                ref, failed, "verify Triton", partial(self._verify_served, name, served)
            )
        if progress.aliases_started:
            self._attempt(
                ref,
                failed,
                "restore aliases",
                partial(deps.aliases.restore, ref, snapshot),
            )
        return failed

    def _alert(
        self,
        ref: CandidateRef,
        target: DeployTarget,
        progress: Progress,
        error: Exception,
        failed: list[str] | None,
    ) -> None:
        if progress.resumed:  # an earlier run loaded it; this one leaves Triton alone
            rollback = f"resumed: Triton serves v{ref.version}, not rolled back"
            if failed:
                rollback += f"; rollback failed at: {', '.join(failed)}"
        elif failed is None:
            rollback = NOTHING_CHANGED
        elif failed:
            rollback = f"rollback failed at: {', '.join(failed)}"
        else:
            rollback = "rollback: ok"
        send_deploy_alert(
            self.deps.alerter, ref, target.environment, progress.step, error, rollback
        )


def send_deploy_alert(
    alerter: Alerter,
    ref: CandidateRef,
    environment: str,
    step: str,
    error: Exception,
    rollback: str,
) -> None:
    subject = ALERT_SUBJECT.format(
        model=ref.model_name, version=ref.version, environment=environment
    )
    text = "\n".join(
        [
            f"model: {ref.model_name}",
            f"version: v{ref.version}",
            f"environment: {environment}",
            f"failed step: {step}",
            f"error: {error!r}",
            rollback,
        ]
    )
    try:
        alerter.send_alert(subject, text)
    except Exception:  # never hides the deploy error
        logger.exception("Could not send the deploy alert for %s", ref.model_name)


def deploy_model(model_name: str, version: str, environment: str) -> DeployResult:
    """Entry point of the deploy_model DAG.

    A setup failure (MLflow auth, Supabase sign-in) emails an alert too; one before
    the alerter exists (settings, mail secrets) only fails the Airflow task."""
    ref = CandidateRef(model_name, version)
    root = project_root()
    settings = get_settings()
    target = DeployTarget.from_settings(environment, settings.triton_deploy)
    target.require(model_name)  # before any connection is opened
    alerter = load_email_notifier(root, settings.comparison_gate)
    with ExitStack() as stack:
        try:
            deps = build_dependencies(root, settings, target, alerter, stack)
        except Exception as error:
            send_deploy_alert(
                alerter, ref, environment, "setup", error, NOTHING_CHANGED
            )
            raise
        return ModelDeployer(deps).deploy(ref, target)


def build_dependencies(
    root: Path,
    settings: Settings,
    target: DeployTarget,
    alerter: Alerter,
    stack: ExitStack,
) -> DeployDependencies:
    """Every connection the deploy needs; `stack` closes the Triton client."""
    configure_mlflow_authentication(root)
    export_settings = settings.triton_export
    gate = settings.comparison_gate
    client = MlflowClient()  # one client for the lifecycle, aliases and fetcher
    lifecycle = CandidateLifecycle(
        client, LifecycleTags.from_settings(settings.mlflow, gate, export_settings)
    )
    triton = stack.enter_context(
        triton_client(
            target.triton_url,
            export_settings.request_timeout_s,
            export_settings.retries,
            export_settings.backoff_s,
            export_settings.load_timeout_s,
        )
    )
    return DeployDependencies(
        lifecycle=lifecycle,
        aliases=AliasManager(
            client,
            lifecycle,
            gate.production_alias,
            settings.triton_deploy.previous_alias,
            gate.candidate_alias,
        ),
        fetcher=ExportFetcher(client, export_settings),
        buckets=connect_buckets(
            root,
            SupabaseApiSettings(),  # pyright: ignore[reportCallIssue]
            settings.triton_deploy,
            export_settings.backoff_s,
        ),
        triton=triton,
        volume=RepositoryVolume(target.repository),
        health=HealthChecker(triton, export_settings.max_batch_size),
        alerter=alerter,
        settings=settings.triton_deploy,
    )


def mark_ready_to_deploy(model_name: str, version: str) -> None:
    """triton_export's last check: approved + candidate + validated -> deployable."""
    ref = CandidateRef(model_name, version)
    configure_mlflow_authentication(project_root())
    lifecycle = load_lifecycle()
    current = lifecycle.status(ref)
    if current in (ApprovalStatus.DEPLOYABLE, ApprovalStatus.DEPLOYED):
        logger.info("%s v%s is already %s", model_name, version, current.value)
        return
    lifecycle.mark_deployable(ref)


def deploy_payload(result: DeployResult) -> dict[str, str | None]:
    """The DAG's XCom value: plain strings."""
    return {**asdict(result), "outcome": result.outcome.value}

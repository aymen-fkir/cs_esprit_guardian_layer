"""Hourly check that Triton serves what the production alias says (spec §3.7).

Every model is checked, one alert per disagreeing model, then one error so the
reconcile_triton task fails. Staging is not reconciled.
"""

from __future__ import annotations

from collections.abc import Sequence

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.deploy.client import Alerter, TritonApi
from guardian_layer.mlops.deploy.exceptions import ReconciliationError
from guardian_layer.mlops.deploy.utils.helpers import project_root, ready_versions
from guardian_layer.mlops.deploy.utils.schema import DeployTarget
from guardian_layer.mlops.gate.notify import load_email_notifier
from guardian_layer.mlops.gate.storage.lifecycle import (
    CandidateLifecycle,
    load_lifecycle,
)
from guardian_layer.mlops.triton.client import triton_client
from guardian_layer.mlops.triton.exceptions import TritonExportError
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

ALERT_SUBJECT = "[guardian-layer] Triton and production disagree: {models}"


class Reconciler:
    def __init__(
        self,
        triton: TritonApi,
        lifecycle: CandidateLifecycle,
        alerter: Alerter,
        production_alias: str,
    ) -> None:
        self.triton = triton
        self.lifecycle = lifecycle
        self.alerter = alerter
        self.production_alias = production_alias

    def _alert(self, models: Sequence[str], text: str) -> None:
        try:
            self.alerter.send_plain(
                ALERT_SUBJECT.format(models=", ".join(models)), text
            )
        except Exception:  # never hides ReconciliationError or skips remaining models
            logger.exception(
                "Could not send the reconciliation alert for %s", ", ".join(models)
            )

    def _problem(self, served: list[str], holder: str | None) -> str | None:
        if not served and holder is None:
            return None
        if served == [holder]:
            return None
        alias = f"v{holder}" if holder else "on no version"
        return (
            f"Triton serves {served} (READY), the {self.production_alias} alias is "
            f"{alias}"
        )

    def check(self, model_names: Sequence[str]) -> None:
        try:
            index = self.triton.repository_index()
        except TritonExportError as error:  # no answer, or an unreadable one
            self._alert(model_names, f"Triton unreachable: {error}")
            raise ReconciliationError(f"Triton unreachable: {error}") from error
        disagree = []
        for name in model_names:
            served = ready_versions(index, name)
            holder = self.lifecycle.holder(name, self.production_alias)
            problem = self._problem(served, holder)
            if problem is None:
                logger.info("%s: Triton and production agree", name)
                continue
            logger.error("%s: %s", name, problem)
            self._alert([name], f"model: {name}\n{problem}")
            disagree.append(name)
        if disagree:
            raise ReconciliationError(
                f"Triton and production disagree for {', '.join(disagree)}"
            )


def reconcile_production() -> None:
    """Entry point of the reconcile_triton DAG."""
    root = project_root()
    configure_mlflow_authentication(root)
    settings = get_settings()
    target = DeployTarget.from_settings("production", settings.triton_deploy)
    export_settings = settings.triton_export
    with triton_client(
        target.triton_url,
        export_settings.request_timeout_s,
        export_settings.retries,
        export_settings.backoff_s,
        export_settings.load_timeout_s,
    ) as triton:
        Reconciler(
            triton,
            load_lifecycle(),
            load_email_notifier(root, settings.comparison_gate),
            settings.comparison_gate.production_alias,
        ).check(target.model_names)

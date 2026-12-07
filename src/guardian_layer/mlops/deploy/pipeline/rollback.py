"""Undo what a failed deploy changed, and only that (#145, spec §3.5).

Every step runs even when an earlier one fails; failed steps are named in the
alert and never replace the deploy's original error.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from guardian_layer.mlops.deploy.exceptions import RollbackMismatchError
from guardian_layer.mlops.deploy.utils.helpers import ready_versions
from guardian_layer.mlops.deploy.utils.schema import Progress
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.logger import get_logger

if TYPE_CHECKING:
    from guardian_layer.mlops.deploy.client import TritonApi
    from guardian_layer.mlops.deploy.pipeline.repository import RepositoryVolume
    from guardian_layer.mlops.deploy.storage.aliases import AliasManager

logger = get_logger(__name__)


class Rollback:
    def __init__(
        self, volume: RepositoryVolume, triton: TritonApi, aliases: AliasManager
    ) -> None:
        self.volume = volume
        self.triton = triton
        self.aliases = aliases

    def run(self, ref: CandidateRef, progress: Progress) -> list[str] | None:
        """None when nothing served had changed; else the rollback steps that failed."""
        snapshot = progress.snapshot
        if snapshot is None or not (
            progress.volume_touched or progress.aliases_started
        ):
            return None
        name = ref.model_name
        failed: list[str] = []
        served = snapshot.served_version
        if progress.resumed:  # Triton serves the new version: reload the one kept
            served = progress.kept_version
        if progress.volume_touched:
            first_deploy = progress.kept_version is None
            self._attempt(
                ref,
                failed,
                "restore volume",
                partial(self.volume.roll_back, name, ref.version, first_deploy),
            )
            if served is None:
                self._attempt(ref, failed, "unload", partial(self.triton.unload, name))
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
                partial(self.aliases.restore, ref, snapshot),
            )
        return failed

    def _reload(self, name: str, version: str) -> None:
        self.triton.load_from_repository(name)
        self.triton.wait_version_ready(name, version)

    def _verify_served(self, name: str, served: str | None) -> None:
        """The unload swallows its errors: ask Triton what it serves now."""
        found = ready_versions(self.triton.repository_index(), name)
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

"""production / previous / candidate moves around a deploy (spec §3.4 step 9, §3.5).

The status tag is not written here: the deployer calls mark_deployed after
promote, so the tag is always the last write (lead's rule, PR #180).
"""

from __future__ import annotations

from guardian_layer.mlops.deploy.utils.schema import AliasSnapshot
from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


class AliasManager:
    def __init__(
        self,
        registry: RegistryClient,
        lifecycle: CandidateLifecycle,
        production_alias: str,
        previous_alias: str,
        candidate_alias: str,
    ) -> None:
        self.registry = registry
        self.lifecycle = lifecycle
        self.production_alias = production_alias
        self.previous_alias = previous_alias
        self.candidate_alias = candidate_alias

    def _set(self, name: str, alias: str, version: str) -> None:
        self.registry.set_registered_model_alias(name, alias, version)
        logger.info("Alias %s -> %s v%s", alias, name, version)

    def _delete(self, name: str, alias: str) -> None:
        self.registry.delete_registered_model_alias(name, alias)
        logger.info("Alias %s removed from %s", alias, name)

    def snapshot(self, model_name: str, served_version: str | None) -> AliasSnapshot:
        return AliasSnapshot(
            served_version=served_version,
            production=self.lifecycle.holder(model_name, self.production_alias),
            previous=self.lifecycle.holder(model_name, self.previous_alias),
        )

    def promote(self, ref: CandidateRef, snapshot: AliasSnapshot) -> None:
        name = ref.model_name
        # skipped on a first deploy, and on a resume where production already moved
        if snapshot.production not in (None, ref.version):
            self._set(name, self.previous_alias, snapshot.production)
        self._set(name, self.production_alias, ref.version)
        # MLflow's delete is a no-op when no version holds the alias
        self._delete(name, self.candidate_alias)

    def restore(self, ref: CandidateRef, snapshot: AliasSnapshot) -> None:
        name = ref.model_name
        for alias, holder in (
            (self.production_alias, snapshot.production),
            (self.previous_alias, snapshot.previous),
        ):
            if holder is None:
                self._delete(name, alias)
            else:
                self._set(name, alias, holder)
        self._set(name, self.candidate_alias, ref.version)

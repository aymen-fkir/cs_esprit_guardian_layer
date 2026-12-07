"""Dataclasses of the Triton deploy (#145)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from guardian_layer.mlops.deploy.exceptions import DeployInputError
from guardian_layer.utils.config import TritonDeploySettings

if TYPE_CHECKING:  # runtime imports would be circular: these modules import schema
    from guardian_layer.mlops.deploy.client import Alerter, BucketStore, TritonApi
    from guardian_layer.mlops.deploy.pipeline.export import ExportFetcher
    from guardian_layer.mlops.deploy.pipeline.health import HealthChecker
    from guardian_layer.mlops.deploy.pipeline.repository import RepositoryVolume
    from guardian_layer.mlops.deploy.storage.aliases import AliasManager
    from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle


class DeployOutcome(StrEnum):
    DEPLOYED = "deployed"
    SKIPPED = "skipped"  # already deployed: nothing touched


@dataclass(frozen=True, slots=True)
class DeployTarget:
    """One environment: its Triton, its model volume, its bucket folder, its models."""

    environment: str
    triton_url: str
    repository: Path
    bucket_prefix: str
    model_names: tuple[str, ...]

    @classmethod
    def from_settings(
        cls, environment: str, settings: TritonDeploySettings
    ) -> DeployTarget:
        found = settings.environments.get(environment)  # pyright: ignore[reportArgumentType]
        if found is None:
            raise DeployInputError(
                f"unknown environment {environment!r} "
                f"(known: {sorted(settings.environments)})"
            )
        return cls(
            environment,
            found.triton_url,
            Path(found.repository_path),
            found.bucket_prefix,
            tuple(found.model_names),
        )

    def require(self, model_name: str) -> None:
        if model_name not in self.model_names:
            raise DeployInputError(
                f"{model_name!r} is not a {self.environment} model "
                f"(allowed: {list(self.model_names)})"
            )


@dataclass(frozen=True, slots=True)
class AliasSnapshot:
    """What was served and who held the aliases before the deploy changed anything."""

    served_version: str | None
    production: str | None
    previous: str | None


@dataclass(slots=True)
class Progress:
    """How far a deploy got, so a rollback undoes only what it changed."""

    step: str = "check"
    snapshot: AliasSnapshot | None = None
    volume_touched: bool = False
    # the highest other version on the volume; None: a rollback removes the folder
    kept_version: str | None = None
    resumed: bool = False  # Triton already served the version: this run loads nothing
    aliases_started: bool = False


@dataclass(frozen=True, slots=True)
class FetchedExport:
    """A downloaded #144 export, checked against its sha256 tag."""

    root: Path
    atol: float

    def config_file(self, model_name: str) -> Path:
        return self.root / "repository" / model_name / "config.pbtxt"

    def version_dir(self, model_name: str, version: str) -> Path:
        return self.root / "repository" / model_name / version

    def sample_file(self) -> Path:
        return self.root / "expected" / "sample.parquet"


@dataclass(frozen=True, slots=True)
class DeployResult:
    model_name: str
    version: str
    environment: str
    previous_version: str | None
    outcome: DeployOutcome


@dataclass(frozen=True, slots=True)
class DeployDependencies:
    lifecycle: CandidateLifecycle
    aliases: AliasManager
    fetcher: ExportFetcher
    buckets: BucketStore
    triton: TritonApi
    volume: RepositoryVolume
    health: HealthChecker
    alerter: Alerter
    settings: TritonDeploySettings

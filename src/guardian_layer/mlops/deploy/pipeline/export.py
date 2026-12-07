"""Fetch a validated #144 export through MLflow and check it is the one validated."""

from __future__ import annotations

import math
from pathlib import Path

from guardian_layer.mlops.deploy.exceptions import ExportIntegrityError
from guardian_layer.mlops.deploy.utils.schema import FetchedExport
from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.config import TritonExportSettings
from guardian_layer.utils.helpers import folder_sha256
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


class ExportFetcher:
    def __init__(self, registry: RegistryClient, tags: TritonExportSettings) -> None:
        self.registry = registry
        self.tags = tags

    def _tag(self, ref: CandidateRef, tags: dict[str, str], key: str) -> str:
        value = tags.get(key)
        if not value:
            raise ExportIntegrityError(
                f"{ref.model_name} v{ref.version} has no {key} tag"
            )
        return value

    def _atol(self, ref: CandidateRef, tags: dict[str, str]) -> float:
        raw = self._tag(ref, tags, self.tags.atol_tag)
        try:
            atol = float(raw)
        except ValueError:
            atol = math.nan
        if not math.isfinite(atol) or atol <= 0:
            raise ExportIntegrityError(
                f"{ref.model_name} v{ref.version} {self.tags.atol_tag} is {raw!r}"
            )
        return atol

    def fetch(self, ref: CandidateRef, dest: Path) -> FetchedExport:
        """Download the version's export into `dest`; refuse it unless its sha256
        equals the tag the validation wrote and its files are all there."""
        version = self.registry.get_model_version(ref.model_name, ref.version)
        tags: dict[str, str] = dict(version.tags)
        # exports validated before #144 wrote the path tag sit at the root (publish.py)
        path = tags.get(self.tags.artifact_path_tag) or self.tags.artifact_path
        expected = self._tag(ref, tags, self.tags.sha_tag)
        atol = self._atol(ref, tags)
        dest.mkdir(parents=True, exist_ok=True)  # MLflow wants it to exist
        local = Path(self.registry.download_artifacts(version.run_id, path, str(dest)))
        actual = folder_sha256(local)
        if actual != expected:
            raise ExportIntegrityError(
                f"{ref.model_name} v{ref.version} export sha256 is {actual}, "
                f"the validated one is {expected}"
            )
        export = FetchedExport(local, atol)
        for needed in (
            export.config_file(ref.model_name),
            export.version_dir(ref.model_name, ref.version),
            export.sample_file(),
        ):
            if not needed.exists():
                raise ExportIntegrityError(
                    f"{ref.model_name} v{ref.version} export has no "
                    f"{needed.relative_to(local).as_posix()}"
                )
        logger.info("Fetched %s v%s export from %s", ref.model_name, ref.version, path)
        return export

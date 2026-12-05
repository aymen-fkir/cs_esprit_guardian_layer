"""The MlflowClient calls the gate makes, as a Protocol so tests can fake them."""

from __future__ import annotations

from typing import Any, Protocol

from guardian_layer.mlops.gate.exceptions import GateInputError
from guardian_layer.mlops.gate.schema import CandidateRef
from guardian_layer.utils.helpers import require_text


class RegistryClient(Protocol):
    def get_model_version(self, name: str, version: str) -> Any: ...

    def get_model_version_by_alias(self, name: str, alias: str) -> Any: ...

    def set_registered_model_alias(
        self, name: str, alias: str, version: str
    ) -> None: ...

    def delete_registered_model_alias(self, name: str, alias: str) -> None: ...

    def set_model_version_tag(
        self, name: str, version: str, key: str, value: Any
    ) -> None: ...

    def get_run(self, run_id: str) -> Any: ...

    def log_dict(
        self, run_id: str, dictionary: dict[str, Any], artifact_file: str
    ) -> None: ...

    def log_text(self, run_id: str, text: str, artifact_file: str) -> None: ...

    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str: ...


def run_id_of(client: RegistryClient, ref: CandidateRef) -> str:
    """The run that logged `ref`; MLflow may return None for a version with no run."""
    run_id = client.get_model_version(ref.model_name, ref.version).run_id
    return require_text(
        run_id, GateInputError(f"{ref.model_name} v{ref.version} has no run id")
    )

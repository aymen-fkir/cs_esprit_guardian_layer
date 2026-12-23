"""The MlflowClient calls the gate makes, as a Protocol so tests can fake them."""

from __future__ import annotations

from typing import Any, Protocol


class RegistryClient(Protocol):
    def get_model_version(self, name: str, version: str) -> Any: ...

    def get_registered_model(self, name: str) -> Any: ...

    def search_model_versions(self, filter_string: str) -> list[Any]: ...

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

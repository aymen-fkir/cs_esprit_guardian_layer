"""In-memory stand-in for the MlflowClient calls the gate makes (#142)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

from mlflow.exceptions import MlflowException


@dataclass
class FakeRegistry:
    # (model, version) -> tags
    version_tags: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict)
    # (model, version) -> run_id
    version_runs: dict[tuple[str, str], str] = field(default_factory=dict)
    # model -> alias -> version
    aliases: dict[str, dict[str, str]] = field(default_factory=dict)
    run_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    run_tags: dict[str, dict[str, str]] = field(default_factory=dict)
    logged_dicts: dict[tuple[str, str], dict] = field(default_factory=dict)
    logged_texts: dict[tuple[str, str], str] = field(default_factory=dict)
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def add_version(
        self, model: str, version: str, tags: dict[str, str], run_id: str = ""
    ) -> None:
        self.version_tags[(model, version)] = dict(tags)
        self.version_runs[(model, version)] = run_id or f"run-{model}-{version}"

    def get_model_version(self, name: str, version: str) -> SimpleNamespace:
        tags = self.version_tags[(name, version)]
        aliases = [a for a, v in self.aliases.get(name, {}).items() if v == version]
        return SimpleNamespace(
            name=name,
            version=version,
            tags=dict(tags),
            aliases=aliases,
            run_id=self.version_runs[(name, version)],
        )

    def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
        version = self.aliases.get(name, {}).get(alias)
        if version is None:
            raise MlflowException(f"alias {alias} not found on {name}")
        return self.get_model_version(name, version)

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.calls.append(("set_alias", name, alias, version))
        self.aliases.setdefault(name, {})[alias] = version

    def delete_registered_model_alias(self, name: str, alias: str) -> None:
        self.calls.append(("delete_alias", name, alias))
        self.aliases.get(name, {}).pop(alias, None)

    def set_model_version_tag(
        self, name: str, version: str, key: str, value: str
    ) -> None:
        self.calls.append(("set_tag", name, version, key, value))
        self.version_tags[(name, version)][key] = value

    def get_run(self, run_id: str) -> SimpleNamespace:
        data = SimpleNamespace(
            metrics=dict(self.run_metrics.get(run_id, {})),
            tags=dict(self.run_tags.get(run_id, {})),
        )
        return SimpleNamespace(data=data, info=SimpleNamespace(run_id=run_id))

    def log_dict(self, run_id: str, dictionary: dict, artifact_file: str) -> None:
        self.logged_dicts[(run_id, artifact_file)] = dictionary

    def log_text(self, run_id: str, text: str, artifact_file: str) -> None:
        self.logged_texts[(run_id, artifact_file)] = text

    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        raise MlflowException(f"no artifacts in the fake registry ({run_id}/{path})")

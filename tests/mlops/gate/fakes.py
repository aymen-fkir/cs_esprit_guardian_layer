"""In-memory stand-in for the MlflowClient calls the gate makes (#142)."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import mlflow.sklearn
import mlflow.xgboost
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
)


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
    # raised by every alias lookup when set, e.g. a server or network failure
    alias_error: MlflowException | None = None
    # raised by every registered-model lookup when set, e.g. no access to the model
    model_error: MlflowException | None = None

    def add_version(
        self, model: str, version: str, tags: dict[str, str], run_id: str = ""
    ) -> None:
        self.version_tags[(model, version)] = dict(tags)
        self.version_runs[(model, version)] = run_id or f"run-{model}-{version}"

    def search_model_versions(self, filter_string: str) -> list[SimpleNamespace]:
        """Only the form expiry sends: name = '<model>' and tags.<key> = '<value>'."""
        match = re.fullmatch(
            r"name = '([^']*)' and tags\.(\w+) = '([^']*)'", filter_string
        )
        assert match, f"unsupported filter {filter_string!r}"
        model, key, value = match.groups()
        self.calls.append(("search", filter_string))
        return [
            SimpleNamespace(name=name, version=version)
            for (name, version), tags in self.version_tags.items()
            if name == model and tags.get(key) == value
        ]

    def get_registered_model(self, name: str) -> SimpleNamespace:
        if self.model_error is not None:
            raise self.model_error
        if not any(model == name for model, _ in self.version_tags):
            raise MlflowException(
                f"Registered Model with name={name} not found", RESOURCE_DOES_NOT_EXIST
            )
        return SimpleNamespace(name=name)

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
        if self.alias_error is not None:
            raise self.alias_error
        version = self.aliases.get(name, {}).get(alias)
        if version is None:  # same error code as MLflow's own registry store
            raise MlflowException(
                f"Registered model alias {alias} not found.", INVALID_PARAMETER_VALUE
            )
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
        self._refuse_overwrite(run_id, artifact_file)
        self.logged_dicts[(run_id, artifact_file)] = dictionary

    def log_text(self, run_id: str, text: str, artifact_file: str) -> None:
        self._refuse_overwrite(run_id, artifact_file)
        self.logged_texts[(run_id, artifact_file)] = text

    def _refuse_overwrite(self, run_id: str, artifact_file: str) -> None:
        """The shared artifact store (Supabase) has no UPDATE policy."""
        key = (run_id, artifact_file)
        if key in self.logged_dicts or key in self.logged_texts:
            raise MlflowException(f"artifact {run_id}/{artifact_file} already exists")

    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        """Serves texts logged with log_text; anything else is missing."""
        if (run_id, path) not in self.logged_texts or dst_path is None:
            raise MlflowException(f"no artifact {run_id}/{path} in the fake registry")
        target = Path(dst_path) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.logged_texts[(run_id, path)], encoding="utf-8")
        return str(target)


class MetaRegistry(FakeRegistry):
    """Serves the production run's training/model files from `meta_dir`.

    Like the MLflow server (probed for #194): a file path returns that one file,
    and a missing artifact raises RESOURCE_DOES_NOT_EXIST. Every requested path is
    recorded in `paths`.
    """

    def __init__(self, meta_dir: Path | None = None) -> None:
        super().__init__()
        self.meta_dir = meta_dir
        self.paths: list[str] = []

    def get_model_version(self, name: str, version: str) -> SimpleNamespace:
        # MLflow answers RESOURCE_DOES_NOT_EXIST for a numeric version it lacks
        if (name, version) not in self.version_runs:
            raise MlflowException(
                f"no version {version} of {name}", RESOURCE_DOES_NOT_EXIST
            )
        return super().get_model_version(name, version)

    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        self.paths.append(path)
        source = None if self.meta_dir is None else self.meta_dir / Path(path).name
        if source is None or not source.is_file():
            raise MlflowException(
                f"no artifact {run_id}/{path}", RESOURCE_DOES_NOT_EXIST
            )
        target = Path(dst_path or ".") / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return str(target)


class SavedModel:
    """A fake `models:/` download: saves `model` with its MLflow flavor."""

    def __init__(self, model: object, flavor: str = "xgboost") -> None:
        self.model = model
        self.flavor = flavor
        self.uris: list[str] = []

    def __call__(self, uri: str, dst: Path) -> Path:
        self.uris.append(uri)
        if self.flavor == "xgboost":
            mlflow.xgboost.save_model(self.model, str(dst))
        else:
            mlflow.sklearn.save_model(self.model, str(dst))
        return dst


class FlakyDownload:
    """Fails `failures` times with a dropped connection, then saves `model`."""

    def __init__(self, model: object, failures: int) -> None:
        self.saved = SavedModel(model)
        self.failures = failures
        self.calls = 0

    def __call__(self, uri: str, dst: Path) -> Path:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("connection reset")
        return self.saved(uri, dst)

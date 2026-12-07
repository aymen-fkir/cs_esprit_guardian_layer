"""In-memory stand-ins for what the deploy talks to (#145): MLflow, buckets, Triton."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
from gate.fakes import FakeRegistry

from guardian_layer.mlops.deploy.utils.schema import AliasSnapshot
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.mlops.triton.schema import ServedModel
from guardian_layer.utils.helpers import folder_sha256

EXPORT_PATH = "triton/abc123-def45678"


def make_export(
    root: Path, model: str, version: str, probas: list[list[float]]
) -> Path:
    """The folder #144 logs: repository/<model>/..., expected/sample.parquet."""
    folder = root / f"export-{model}-{version}"
    model_dir = folder / "repository" / model
    (model_dir / version).mkdir(parents=True)
    (model_dir / "config.pbtxt").write_text(f'name: "{model}"\n', encoding="utf-8")
    (model_dir / version / "model.ubj").write_bytes(f"model {version}".encode())
    (folder / "expected").mkdir()
    columns: dict[str, list[float]] = {
        "feat_0": [float(i) for i in range(len(probas))],
        "feat_1": [float(i) * 2 for i in range(len(probas))],
    }
    for index in range(len(probas[0])):
        columns[f"proba_{index}"] = [row[index] for row in probas]
    pl.DataFrame(columns).write_parquet(folder / "expected" / "sample.parquet")
    return folder


@dataclass
class DeployRegistry(FakeRegistry):
    # (run_id, artifact path) -> local folder served by download_artifacts
    exports: dict[tuple[str, str], Path] = field(default_factory=dict)
    # ("set_alias", alias) or ("set_tag", value) -> error raised by that call
    failures: dict[tuple[str, str], Exception] = field(default_factory=dict)

    def add_export(
        self, model: str, version: str, folder: Path, status: str = "deployable"
    ) -> None:
        run_id = f"run-{model}-{version}"
        self.add_version(
            model,
            version,
            {
                "approval_status": status,
                "triton_export": "validated",
                "triton_export_path": EXPORT_PATH,
                "triton_export_sha256": folder_sha256(folder),
                "triton_export_atol": "1e-05",
            },
            run_id,
        )
        self.exports[(run_id, EXPORT_PATH)] = folder

    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        assert dst_path is not None
        target = Path(dst_path) / path  # MLflow keeps the artifact's relative path
        shutil.copytree(self.exports[(run_id, path)], target)
        return str(target)

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        error = self.failures.pop(("set_alias", alias), None)
        if error is not None:
            raise error
        super().set_registered_model_alias(name, alias, version)

    def set_model_version_tag(
        self, name: str, version: str, key: str, value: str
    ) -> None:
        error = self.failures.pop(("set_tag", value), None)
        if error is not None:
            raise error
        super().set_model_version_tag(name, version, key, value)


@dataclass
class FakeBuckets:
    objects: dict[tuple[str, str], bytes] = field(default_factory=dict)
    fail_upload: Exception | None = None

    def upload_files(self, bucket: str, prefix: str, files: list[Path]) -> None:
        if self.fail_upload is not None:
            raise self.fail_upload
        for path in files:
            self.objects[(bucket, f"{prefix}{path.name}")] = path.read_bytes()

    def download_folder(self, bucket: str, prefix: str, dest: Path) -> list[Path]:
        written = []
        for (name, key), data in sorted(self.objects.items()):
            rest = key[len(prefix) :]
            if name == bucket and key.startswith(prefix) and "/" not in rest:
                path = dest / rest
                path.write_bytes(data)
                written.append(path)
        return written


@dataclass
class FakeTriton:
    """Serves, like Triton with no version_policy, the highest version folder of a
    model on `volume` that it was last asked to load, until the next load or unload
    (a model loaded at construction is read from the volume)."""

    volume: Path
    probas: list[list[float]] = field(default_factory=list)
    loaded: set[str] = field(default_factory=set)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    # method name -> errors raised by its next calls, in order
    failures: dict[str, list[Exception]] = field(default_factory=dict)
    extra_index: list[ServedModel] = field(default_factory=list)
    pinned: dict[str, str] = field(default_factory=dict)  # model -> version it loaded
    unload_ignored: bool = False  # the real unload logs its errors and returns

    def _maybe_fail(self, name: str) -> None:
        pending = self.failures.get(name)
        if pending:
            raise pending.pop(0)

    def _highest(self, model: str) -> str | None:
        folder = self.volume / model
        if not (folder / "config.pbtxt").is_file():
            return None
        versions = [p.name for p in folder.iterdir() if p.is_dir() and p.name.isdigit()]
        return max(versions, key=int) if versions else None

    def _served(self, model: str) -> str | None:
        if model not in self.loaded:
            return None
        return self.pinned.get(model) or self._highest(model)

    def load_from_repository(self, model_name: str) -> None:
        self.calls.append(("load", model_name))
        self._maybe_fail("load")
        self.loaded.add(model_name)
        highest = self._highest(model_name)
        if highest is None:
            self.pinned.pop(model_name, None)
        else:
            self.pinned[model_name] = highest

    def wait_version_ready(self, model_name: str, version: str) -> None:
        self.calls.append(("ready", model_name, version))
        self._maybe_fail("ready")
        if self._served(model_name) != version:
            raise AssertionError(f"{model_name} v{version} is not what is served")

    def infer(
        self,
        model_name: str,
        features: npt.NDArray[np.float32],
        max_batch_size: int,
        version: str | None = None,
    ) -> npt.NDArray[np.float32]:
        self.calls.append(("infer", model_name, str(version)))
        self._maybe_fail("infer")
        return np.array(self.probas, dtype=np.float32)

    def repository_index(self) -> list[ServedModel]:
        self.calls.append(("index",))
        self._maybe_fail("index")
        served = [
            ServedModel(model, version, "READY")
            for model in sorted(self.loaded)
            if (version := self._served(model)) is not None
        ]
        return served + self.extra_index

    def unload(self, model_name: str) -> None:
        self.calls.append(("unload", model_name))
        if not self.unload_ignored:
            self.loaded.discard(model_name)
            self.pinned.pop(model_name, None)


@dataclass
class FakeAlerter:
    sent: list[tuple[str, str]] = field(default_factory=list)
    error: Exception | None = None  # raised by every send when set

    def send_plain(self, subject: str, body: str) -> None:
        if self.error is not None:
            raise self.error
        self.sent.append((subject, body))


@dataclass
class FakeAliases:
    """Records alias restores; raises `error` instead when it is set."""

    restored: list[tuple[str, AliasSnapshot]] = field(default_factory=list)
    error: Exception | None = None

    def restore(self, ref: CandidateRef, snapshot: AliasSnapshot) -> None:
        if self.error is not None:
            raise self.error
        self.restored.append((ref.version, snapshot))


class BrokenVolume:
    """A repository volume whose rollback always fails."""

    def roll_back(self, model: str, version: str, first_deploy: bool) -> None:
        raise OSError(f"cannot restore {model} v{version}")

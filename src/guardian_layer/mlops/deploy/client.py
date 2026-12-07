"""What the deploy calls besides MLflow, as Protocols so tests can fake them.

MLflow goes through the gate's `RegistryClient` (`mlops/gate/client.py`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from guardian_layer.mlops.triton.schema import ServedModel


class BucketStore(Protocol):
    def upload_files(self, bucket: str, prefix: str, files: Sequence[Path]) -> None:
        """Each file goes to `<prefix><file name>`, overwriting what is there."""
        ...

    def download_folder(self, bucket: str, prefix: str, dest: Path) -> list[Path]:
        """Every file directly under `prefix`, written into `dest`."""
        ...


class TritonApi(Protocol):
    def load_from_repository(self, model_name: str) -> None: ...

    def wait_version_ready(self, model_name: str, version: str) -> None: ...

    def infer(
        self,
        model_name: str,
        features: npt.NDArray[np.float32],
        max_batch_size: int,
        version: str | None = None,
    ) -> npt.NDArray[np.float32]: ...

    def repository_index(self) -> list[ServedModel]: ...

    def unload(self, model_name: str) -> None: ...


class Alerter(Protocol):
    def send_plain(self, subject: str, body: str) -> None: ...

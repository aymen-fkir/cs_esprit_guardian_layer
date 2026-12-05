"""Fetch one registered model version for the Triton export (#144).

Reads the version from the registry, downloads its MLflow model folder, picks the
loader registered for its flavor (LoaderFactory), loads it (the reference the
Triton predictions are compared with) and reads the run's `dataset_uri` tag.
Every value MLflow hands back is checked before it is used.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import mlflow.artifacts
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient

from guardian_layer.mlops.triton.exceptions import (
    MissingDatasetError,
    MissingRunError,
    ModelVersionNotFoundError,
    UnsupportedFlavorError,
)
from guardian_layer.mlops.triton.factory import LoaderFactory
from guardian_layer.mlops.triton.schema import ModelRef, SourceModel
from guardian_layer.utils.helpers import require_text
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

Download = Callable[[str, Path], Path]
FLAVOR_FIELDS = ("data", "model_format")


def download_artifacts(uri: str, dst: Path) -> Path:
    """MLflow's downloader; injected so tests need no server."""
    return Path(
        mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(dst))
    )


def model_version(client: MlflowClient, model_name: str, version: str) -> ModelVersion:
    """The registry entry; a missing version raises ModelVersionNotFoundError."""
    try:
        return client.get_model_version(model_name, version)
    except MlflowException as error:
        if error.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            raise ModelVersionNotFoundError(
                f"model {model_name!r} has no version {version}"
            ) from error
        raise


def run_id_of(found: ModelVersion) -> str:
    """The version's run id; a version without one has nothing to export."""
    return require_text(
        found.run_id,
        MissingRunError(f"model {found.name!r} version {found.version} has no run"),
    )


class ModelSource:
    """Gets a model version, its file and its test-data location from MLflow."""

    def __init__(
        self,
        client: MlflowClient,
        dataset_uri_tag: str,
        download: Download = download_artifacts,
    ) -> None:
        self.client = client
        self.dataset_uri_tag = dataset_uri_tag
        self.download = download

    def fetch(self, model_name: str, version: str, workdir: Path) -> SourceModel:
        run_id = run_id_of(model_version(self.client, model_name, version))
        model_dir = self.download(f"models:/{model_name}/{version}", workdir)
        flavor_name, flavor = self.flavor(model_dir)
        loaded = LoaderFactory.create(flavor_name).load(model_dir, flavor)
        ref = ModelRef(model_name, version, run_id, self.dataset_uri(run_id))
        logger.info(
            "Fetched %s v%s (run %s): %s %s, %d features, %d classes",
            model_name,
            version,
            run_id,
            flavor_name,
            loaded.file.model_format,
            loaded.file.num_feature,
            loaded.file.num_class,
        )
        return SourceModel(ref=ref, file=loaded.file, predict=loaded.predict)

    def flavor(self, model_dir: Path) -> tuple[str, Mapping[str, Any]]:
        """The first flavor in the MLmodel file that has a registered loader."""
        flavors = Model.load(str(model_dir / "MLmodel")).flavors
        known = LoaderFactory.names()
        name = next((flavor for flavor in flavors if flavor in known), None)
        if name is None:
            raise UnsupportedFlavorError(
                f"{model_dir.name} has flavors {sorted(flavors)}, none with a "
                f"loader (known: {known})"
            )
        flavor = flavors[name]
        for field in FLAVOR_FIELDS:
            require_text(
                flavor.get(field),
                UnsupportedFlavorError(f"{name} flavor has no {field!r} entry"),
            )
        return name, flavor

    def dataset_uri(self, run_id: str) -> str:
        return require_text(
            self.client.get_run(run_id).data.tags.get(self.dataset_uri_tag),
            MissingDatasetError(
                f"run {run_id} has no {self.dataset_uri_tag!r} tag: no test data"
            ),
        )

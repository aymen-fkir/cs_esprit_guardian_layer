"""Fetch one registered model version for the Triton export (#144).

Reads the version from the registry, downloads its MLflow model folder, checks it
is an XGBoost model in a format Triton can serve, loads it (the reference the
Triton predictions are compared with) and reads the run's `dataset_uri` tag.
"""

from collections.abc import Callable
from pathlib import Path

import mlflow.artifacts
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from guardian_layer.mlops.triton.exceptions import (
    MissingDatasetError,
    ModelVersionNotFoundError,
    UnsupportedFlavorError,
    UnsupportedModelFormatError,
)
from guardian_layer.mlops.triton.pipeline.formats import triton_format
from guardian_layer.mlops.triton.schema import ModelFile, ModelRef, SourceModel
from guardian_layer.utils.logger import get_logger
from mlflow import xgboost as mlflow_xgboost

logger = get_logger(__name__)

Download = Callable[[str, Path], Path]
FLAVOR = "xgboost"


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
        run_id = self.run_id(model_name, version)
        model_dir = self.download(f"models:/{model_name}/{version}", workdir)
        path, model_format = self.model_file(model_dir)
        classifier = self.load(model_dir, path)
        ref = ModelRef(model_name, version, run_id, self.dataset_uri(run_id))
        file = ModelFile(
            path=path,
            model_format=model_format,
            num_feature=int(classifier.get_booster().num_features()),
            num_class=int(classifier.n_classes_),
        )
        logger.info(
            "Fetched %s v%s (run %s): %s, %d features, %d classes",
            model_name,
            version,
            run_id,
            model_format,
            file.num_feature,
            file.num_class,
        )
        return SourceModel(ref=ref, file=file, classifier=classifier)

    def run_id(self, model_name: str, version: str) -> str:
        return str(model_version(self.client, model_name, version).run_id)

    def model_file(self, model_dir: Path) -> tuple[Path, str]:
        """The XGBoost file and its format, from the MLmodel flavor."""
        flavor = Model.load(str(model_dir / "MLmodel")).flavors.get(FLAVOR)
        if flavor is None:
            raise UnsupportedFlavorError(
                f"{model_dir.name} was not logged with mlflow.xgboost"
            )
        model_format = str(flavor["model_format"])
        triton_format(model_format)  # unsupported format: fail before any work
        return model_dir / str(flavor["data"]), model_format

    def load(self, model_dir: Path, path: Path) -> XGBClassifier:
        try:
            model = mlflow_xgboost.load_model(str(model_dir))
        except XGBoostError as error:
            raise UnsupportedModelFormatError(
                f"XGBoost cannot read {path.name}: {error}"
            ) from error
        if not isinstance(model, XGBClassifier):
            raise UnsupportedFlavorError(
                f"expected an XGBClassifier, got {type(model).__name__}"
            )
        return model

    def dataset_uri(self, run_id: str) -> str:
        uri = self.client.get_run(run_id).data.tags.get(self.dataset_uri_tag)
        if not uri:
            raise MissingDatasetError(
                f"run {run_id} has no {self.dataset_uri_tag!r} tag: no test data"
            )
        return str(uri)

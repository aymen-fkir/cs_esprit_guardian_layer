"""Fetch one registered model version for the Triton export (#144).

Reads the version from the registry, downloads its MLflow model folder, loads it
through the shared loader of its flavor (mlops/model_loading; the reference the
Triton predictions are compared with), checks Triton can serve its format and
reads the run's `dataset_uri` tag and downloads the run's meta.json, which the
repository puts next to the model for Flink (#194).
Every value MLflow hands back is checked before it is used.
"""

from pathlib import Path

from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient

from guardian_layer.mlops.gate.pipeline.scoring import META_ARTIFACT
from guardian_layer.mlops.model_loading.load import (
    Download,
    download_artifacts,
    load_model,
)
from guardian_layer.mlops.triton.exceptions import (
    MissingDatasetError,
    MissingMetaError,
    MissingRunError,
    ModelVersionNotFoundError,
)
from guardian_layer.mlops.triton.pipeline.formats import triton_format
from guardian_layer.mlops.triton.schema import ModelRef, SourceModel
from guardian_layer.utils.helpers import require_text
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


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
        meta_file: str,
        download: Download = download_artifacts,
    ) -> None:
        self.client = client
        self.dataset_uri_tag = dataset_uri_tag
        self.meta_file = meta_file
        self.download = download

    def fetch(self, model_name: str, version: str, workdir: Path) -> SourceModel:
        run_id = run_id_of(model_version(self.client, model_name, version))
        # before the weights: a run without meta.json fails without a model download
        meta_path = self.meta(run_id, workdir / "meta")
        model_dir = self.download(f"models:/{model_name}/{version}", workdir)
        loaded = load_model(model_dir)
        # a format Triton cannot serve fails here, before any sampling
        triton_format(loaded.model.file.model_format)
        ref = ModelRef(model_name, version, run_id, self.dataset_uri(run_id))
        logger.info(
            "Fetched %s v%s (run %s): %s %s, %d features, %d classes",
            model_name,
            version,
            run_id,
            loaded.flavor,
            loaded.model.file.model_format,
            loaded.model.file.num_feature,
            loaded.model.file.num_class,
        )
        return SourceModel(
            ref=ref,
            file=loaded.model.file,
            predict=loaded.model.predict,
            meta_path=meta_path,
        )

    def meta(self, run_id: str, workdir: Path) -> Path:
        """Only the run's meta.json; a run without one raises MissingMetaError."""
        artifact = f"{META_ARTIFACT}/{self.meta_file}"
        try:
            return Path(self.client.download_artifacts(run_id, artifact, str(workdir)))
        except MlflowException as error:
            if error.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                raise MissingMetaError(f"run {run_id} has no {artifact}") from error
            raise

    def dataset_uri(self, run_id: str) -> str:
        return require_text(
            self.client.get_run(run_id).data.tags.get(self.dataset_uri_tag),
            MissingDatasetError(
                f"run {run_id} has no {self.dataset_uri_tag!r} tag: no test data"
            ),
        )

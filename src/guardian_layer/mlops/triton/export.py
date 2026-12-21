"""Export one registered model version to Triton (#144).

`export_to_triton(model_name, version)` is the entry point; the Airflow DAG
calls it inside the training image (no command line). The exporter itself is
picked by name from ExporterFactory (`triton_export.exporter_name`).
"""

from dataclasses import asdict
from pathlib import Path

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.triton.client import TritonClient, triton_client
from guardian_layer.mlops.triton.exceptions import MissingDatasetError
from guardian_layer.mlops.triton.factory import ExporterFactory
from guardian_layer.mlops.triton.pipeline.compare import PredictionComparer
from guardian_layer.mlops.triton.pipeline.expected import ExpectedResults
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.mlops.triton.pipeline.repository import RepositoryBuilder
from guardian_layer.mlops.triton.pipeline.sample import SplitSampler, storage_options
from guardian_layer.mlops.triton.pipeline.source import ModelSource
from guardian_layer.mlops.triton.schema import ExportDependencies, TritonExport
from guardian_layer.mlops.triton.storage.publish import ExportPublisher
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.utils.config import TritonExportSettings, get_settings
from guardian_layer.utils.helpers import find_project_root


def export_to_triton(model_name: str, version: str) -> TritonExport:
    """Export one version with the shipped settings; #145 deploys the result."""
    root = repository_root()
    # same login as the training runner: the airflow user, password from secrets/
    configure_mlflow_authentication(root)
    try:
        # the same bucket settings and secret files the training code reads
        s3 = load_s3_settings(root)
    except (FileNotFoundError, ValueError) as error:
        raise MissingDatasetError(
            f"cannot read the dataset bucket settings: {error}"
        ) from error
    settings = get_settings().triton_export
    with triton_client(
        settings.validation_url,
        settings.request_timeout_s,
        settings.retries,
        settings.backoff_s,
        settings.load_timeout_s,
    ) as triton:
        deps = build_dependencies(
            settings,
            get_settings().inference.meta_file,
            storage_options(s3),
            triton,
            MlflowClient(),
        )
        exporter = ExporterFactory(deps).create(settings.exporter_name)
        return exporter.export(model_name, version)


def build_dependencies(
    settings: TritonExportSettings,
    meta_file: str,
    storage_options: dict[str, str],
    triton: TritonClient,
    client: MlflowClient,
) -> ExportDependencies:
    """The export steps wired to MLflow, the dataset store and the given Triton."""
    renderer = ModelConfigRenderer(settings.max_batch_size)
    return ExportDependencies(
        source=ModelSource(client, settings.dataset_uri_tag, meta_file),
        sampler=SplitSampler(
            settings.sample_rows, settings.min_rows_per_class, storage_options
        ),
        builder=RepositoryBuilder(renderer, meta_file),
        renderer=renderer,
        triton=triton,
        comparer=PredictionComparer(settings.atol),
        expected=ExpectedResults(),
        publisher=ExportPublisher(
            client,
            settings.artifact_path,
            settings.export_tag,
            settings.sha_tag,
            settings.atol_tag,
            settings.error_tag,
            settings.artifact_path_tag,
        ),
        max_batch_size=settings.max_batch_size,
        atol=settings.atol,
    )


def export_payload(result: TritonExport) -> dict[str, str | bool]:
    """The result as plain data, for an Airflow task's return value (XCom)."""
    return asdict(result)


def repository_root() -> Path:
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("Run the export inside the repository.")
    return root

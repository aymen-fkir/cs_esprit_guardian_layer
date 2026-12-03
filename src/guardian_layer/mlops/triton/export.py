"""Export one registered model version to Triton's repository format (#144).

    uv run python -m guardian_layer.mlops.triton.export <model_name> <version>

Builds the folder, loads it into the validation Triton, checks Triton predicts
what the MLflow model predicts on the model's own test rows, then stores the
folder and the expected results on the version's run and tags it validated.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import numpy as np
import numpy.typing as npt
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.triton.client import TritonClient
from guardian_layer.mlops.triton.exceptions import (
    MissingDatasetError,
    TritonExportError,
)
from guardian_layer.mlops.triton.pipeline.compare import PredictionComparer
from guardian_layer.mlops.triton.pipeline.expected import ExpectedResults
from guardian_layer.mlops.triton.pipeline.formats import triton_format
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.mlops.triton.pipeline.repository import RepositoryBuilder
from guardian_layer.mlops.triton.pipeline.sample import SplitSampler, storage_options
from guardian_layer.mlops.triton.pipeline.source import ModelSource
from guardian_layer.mlops.triton.schema import SourceModel, TritonExport
from guardian_layer.mlops.triton.storage.publish import ExportPublisher
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.utils.config import TritonExportSettings, get_settings
from guardian_layer.utils.helpers import find_project_root, folder_sha256
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

EXPORT_ERRORS = (TritonExportError, MlflowException, httpx.HTTPError)


class TritonExporter:
    """Runs the export steps in order; any failure tags the version failed."""

    def __init__(
        self,
        source: ModelSource,
        sampler: SplitSampler,
        builder: RepositoryBuilder,
        renderer: ModelConfigRenderer,
        triton: TritonClient,
        comparer: PredictionComparer,
        expected: ExpectedResults,
        publisher: ExportPublisher,
        max_batch_size: int,
        atol: float,
    ) -> None:
        self.source = source
        self.sampler = sampler
        self.builder = builder
        self.renderer = renderer
        self.triton = triton
        self.comparer = comparer
        self.expected = expected
        self.publisher = publisher
        self.max_batch_size = max_batch_size
        self.atol = atol

    def export(self, model_name: str, version: str) -> TritonExport:
        stored = self.publisher.stored(model_name, version)
        if stored is not None:
            logger.info("%s v%s is already validated", model_name, version)
            return stored
        try:
            with TemporaryDirectory() as tmp:
                return self.run(model_name, version, Path(tmp))
        except Exception as error:
            # any failure, expected or not, must leave the version tagged failed
            self.publisher.mark_failed(model_name, version, error)
            raise

    def run(self, model_name: str, version: str, tmp: Path) -> TritonExport:
        source = self.source.fetch(model_name, version, tmp / "source")
        sample = self.sampler.sample(source.ref.dataset_uri, source.file.num_feature)
        reference = source.classifier.predict_proba(sample.features).astype(np.float32)
        staging = tmp / "staging"
        self.builder.build(
            source, triton_format(source.file.model_format), staging / "repository"
        )
        actual = self.predict(source, sample.features)
        self.comparer.compare(reference, actual)
        self.expected.write(sample, reference, staging / "expected" / "sample.parquet")
        return self.publisher.publish(
            source.ref, staging, folder_sha256(staging), self.atol
        )

    def predict(
        self, source: SourceModel, features: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        """Load the model into the validation Triton, infer, always unload.

        The name in Triton is unique per export: two exports of one model running
        at once would otherwise replace and unload each other's model.
        """
        name = f"{source.ref.model_name}-v{source.ref.version}-{uuid4().hex[:8]}"
        fmt = triton_format(source.file.model_format)
        config = self.renderer.build(
            name, fmt, source.file.num_feature, source.file.num_class
        )
        files = {f"{source.ref.version}/{fmt.filename}": source.file.path.read_bytes()}
        try:
            self.triton.load(name, self.renderer.to_json(config), files)
            self.triton.wait_ready(name)
            return self.triton.infer(name, features, self.max_batch_size)
        finally:
            self.triton.unload(name)


def build_exporter(
    settings: TritonExportSettings, storage_options: dict[str, str]
) -> TritonExporter:
    """The exporter wired to MLflow, the dataset store and the validation Triton."""
    client = MlflowClient()
    renderer = ModelConfigRenderer(settings.max_batch_size)
    http = httpx.Client(
        base_url=settings.validation_url, timeout=settings.request_timeout_s
    )
    return TritonExporter(
        source=ModelSource(client, settings.dataset_uri_tag),
        sampler=SplitSampler(
            settings.sample_rows, settings.min_rows_per_class, storage_options
        ),
        builder=RepositoryBuilder(renderer),
        renderer=renderer,
        triton=TritonClient(
            http,
            settings.retries,
            backoff_s=settings.backoff_s,
            load_timeout_s=settings.load_timeout_s,
        ),
        comparer=PredictionComparer(settings.atol),
        expected=ExpectedResults(),
        publisher=ExportPublisher(
            client,
            settings.artifact_path,
            settings.export_tag,
            settings.sha_tag,
            settings.atol_tag,
            settings.error_tag,
        ),
        max_batch_size=settings.max_batch_size,
        atol=settings.atol,
    )


def export_to_triton(model_name: str, version: str) -> TritonExport:
    """Export one version with the shipped settings; #145 deploys the result."""
    root = repository_root()
    try:
        # the same bucket settings and secret files the training code reads
        s3 = load_s3_settings(root)
    except (FileNotFoundError, ValueError) as error:
        raise MissingDatasetError(
            f"cannot read the dataset bucket settings: {error}"
        ) from error
    exporter = build_exporter(get_settings().triton_export, storage_options(s3))
    return exporter.export(model_name, version)


def repository_root() -> Path:
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("Run the export inside the repository.")
    return root


def main(argv: Sequence[str] | None = None) -> int:
    commands = argparse.ArgumentParser(
        prog="python -m guardian_layer.mlops.triton.export"
    )
    commands.add_argument("model_name")
    commands.add_argument("version")
    args = commands.parse_args(argv)
    # same login as the training runner: the airflow user, password from secrets/
    configure_mlflow_authentication(repository_root())
    try:
        result = export_to_triton(args.model_name, args.version)
    except EXPORT_ERRORS as error:
        logger.error(
            "Triton export of %s v%s failed: %s", args.model_name, args.version, error
        )
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

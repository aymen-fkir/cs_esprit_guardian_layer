"""Export to Triton's FIL backend (#144).

Builds the folder, loads it into the validation Triton, checks Triton predicts
what the MLflow model predicts on the model's own test rows, then stores the
folder and the expected results on the version's run and tags it validated.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import numpy.typing as npt

from guardian_layer.mlops.triton.factory import ExporterFactory
from guardian_layer.mlops.triton.interface.exporter import Exporter
from guardian_layer.mlops.triton.pipeline.formats import triton_format
from guardian_layer.mlops.triton.schema import SourceModel, TritonExport
from guardian_layer.utils.helpers import folder_sha256
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


@ExporterFactory.register("fil")
class FilExporter(Exporter):
    """Runs the export steps in order; any failure tags the version failed."""

    def export(self, model_name: str, version: str) -> TritonExport:
        stored = self.deps.publisher.stored(model_name, version)
        if stored is not None:
            logger.info("%s v%s is already validated", model_name, version)
            return stored
        try:
            with TemporaryDirectory() as tmp:
                return self.run(model_name, version, Path(tmp))
        except Exception as error:
            # any failure, expected or not, must leave the version tagged failed
            self.deps.publisher.mark_failed(model_name, version, error)
            raise

    def run(self, model_name: str, version: str, tmp: Path) -> TritonExport:
        deps = self.deps
        source = deps.source.fetch(model_name, version, tmp / "source")
        sample = deps.sampler.sample(source.ref.dataset_uri, source.file.num_feature)
        reference = source.predict(sample.features).astype(np.float32)
        staging = tmp / "staging"
        deps.builder.build(
            source, triton_format(source.file.model_format), staging / "repository"
        )
        actual = self.predict(source, sample.features)
        deps.comparer.compare(reference, actual)
        deps.expected.write(sample, reference, staging / "expected" / "sample.parquet")
        return deps.publisher.publish(
            source.ref, staging, folder_sha256(staging), deps.atol
        )

    def predict(
        self, source: SourceModel, features: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        """Load the model into the validation Triton, infer, always unload.

        The name in Triton is unique per export: two exports of one model running
        at once would otherwise replace and unload each other's model.
        """
        deps = self.deps
        name = f"{source.ref.model_name}-v{source.ref.version}-{uuid4().hex[:8]}"
        fmt = triton_format(source.file.model_format)
        config = deps.renderer.build(
            name, fmt, source.file.num_feature, source.file.num_class
        )
        files = {f"{source.ref.version}/{fmt.filename}": source.file.path.read_bytes()}
        try:
            deps.triton.load(name, deps.renderer.to_json(config), files)
            deps.triton.wait_ready(name)
            return deps.triton.infer(name, features, deps.max_batch_size)
        finally:
            deps.triton.unload(name)

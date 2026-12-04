"""Store a validated Triton export on the model version's run (#144).

Artifacts go up first and the `validated` tag is set last, so a version that
carries the tag always has its files. #145 deploys only tagged versions.
"""

from pathlib import Path
from uuid import uuid4

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient

from guardian_layer.mlops.triton.exceptions import MissingRunError
from guardian_layer.mlops.triton.pipeline.source import model_version, run_id_of
from guardian_layer.mlops.triton.schema import ExportStatus, ModelRef, TritonExport
from guardian_layer.utils.helpers import require_text
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

ERROR_TAG_CHARS = 250


class ExportPublisher:
    """Uploads the export folder and tags the version validated or failed."""

    def __init__(
        self,
        client: MlflowClient,
        artifact_path: str,
        export_tag: str,
        sha_tag: str,
        atol_tag: str,
        error_tag: str,
        artifact_path_tag: str = "triton_export_path",
    ) -> None:
        self.client = client
        self.artifact_path = artifact_path
        self.export_tag = export_tag
        self.sha_tag = sha_tag
        self.atol_tag = atol_tag
        self.error_tag = error_tag
        self.artifact_path_tag = artifact_path_tag

    def stored(self, model_name: str, version: str) -> TritonExport | None:
        """The earlier result when this version is already validated."""
        found = model_version(self.client, model_name, version)
        tags = found.tags
        if tags.get(self.export_tag) != ExportStatus.VALIDATED:
            return None
        export_path = tags.get(self.artifact_path_tag) or self.artifact_path
        return self.result(
            model_name,
            version,
            run_id_of(found),
            tags.get(self.sha_tag, ""),
            export_path,
            reused=True,
        )

    def publish(
        self, ref: ModelRef, staging: Path, sha256: str, atol: float
    ) -> TritonExport:
        # Use a unique attempt directory so re-exports never overwrite objects in an
        # append-only artifact bucket (no UPDATE policy on mlflow-artifacts).
        export_path = f"{self.artifact_path}/{sha256[:12]}-{uuid4().hex[:8]}"
        self.client.log_artifacts(ref.run_id, str(staging), export_path)
        self.tag(ref.model_name, ref.version, self.atol_tag, f"{atol:g}")
        self.tag(ref.model_name, ref.version, self.sha_tag, sha256)
        self.tag(ref.model_name, ref.version, self.artifact_path_tag, export_path)
        self.clear_error(ref.model_name, ref.version)
        self.tag(
            ref.model_name, ref.version, self.export_tag, ExportStatus.VALIDATED.value
        )
        result = self.result(
            ref.model_name, ref.version, ref.run_id, sha256, export_path, reused=False
        )
        logger.info(
            "Triton export of %s v%s validated: %s",
            ref.model_name,
            ref.version,
            result.artifact_uri,
        )
        return result

    def clear_error(self, model_name: str, version: str) -> None:
        """Remove any stale error tag from a previous failed export attempt."""
        try:
            self.client.delete_model_version_tag(model_name, version, self.error_tag)
        except MlflowException as error:
            if error.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                raise

    def mark_failed(self, model_name: str, version: str, error: Exception) -> None:
        """Never raises: a tagging error must not replace the export's error."""
        reason = f"{type(error).__name__}: {error}"[:ERROR_TAG_CHARS]
        try:
            self.tag(model_name, version, self.export_tag, ExportStatus.FAILED.value)
            self.tag(model_name, version, self.error_tag, reason)
        except MlflowException as tag_error:
            logger.warning(
                "Could not tag %s v%s as failed: %s", model_name, version, tag_error
            )

    def tag(self, model_name: str, version: str, key: str, value: str) -> None:
        self.client.set_model_version_tag(model_name, version, key, value)

    def result(
        self,
        model_name: str,
        version: str,
        run_id: str,
        sha256: str,
        export_path: str,
        reused: bool,
    ) -> TritonExport:
        run_uri = require_text(
            self.client.get_run(run_id).info.artifact_uri,
            MissingRunError(f"run {run_id} has no artifact location"),
        )
        return TritonExport(
            model_name=model_name,
            version=version,
            artifact_uri=f"{run_uri}/{export_path}",
            sha256=sha256,
            reused=reused,
        )

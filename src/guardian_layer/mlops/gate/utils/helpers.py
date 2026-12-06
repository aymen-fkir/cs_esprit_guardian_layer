"""Small helpers of the comparison gate (#142)."""

from __future__ import annotations

from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.exceptions import GateInputError
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.helpers import require_text


def run_id_of(client: RegistryClient, ref: CandidateRef) -> str:
    """The run that logged `ref`; MLflow may return None for a version with no run."""
    run_id = client.get_model_version(ref.model_name, ref.version).run_id
    return require_text(
        run_id, GateInputError(f"{ref.model_name} v{ref.version} has no run id")
    )


def review_link(ui_url: str, ref: CandidateRef) -> str:
    """MLflow UI page of the version; `ui_url` is the browser address, not the
    Docker-internal tracking URI."""
    return f"{ui_url.rstrip('/')}/#/models/{ref.model_name}/versions/{ref.version}"

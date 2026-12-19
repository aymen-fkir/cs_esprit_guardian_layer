"""The model the training DAGs label new windows with: the version holding the
production alias in MLflow (#194), loaded the way the comparison gate loads it."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from mlflow.tracking import MlflowClient
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from guardian_layer.ai.dataset_builder.pipeline.labeling import PredictorLabeler
from guardian_layer.mlops.exceptions import NoProductionModelError
from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.pipeline.scoring import is_transient, load_version
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.helpers import run_id_of
from guardian_layer.mlops.gate.utils.schema import CandidateRef, LifecycleTags
from guardian_layer.mlops.model_loading.load import Download, download_artifacts
from guardian_layer.utils.config import Settings
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


class ProductionLabelerSource:
    def __init__(
        self,
        client: RegistryClient,
        lifecycle: CandidateLifecycle,
        production_alias: str,
        meta_file: str,
        attempts: int,
        download: Download = download_artifacts,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._lifecycle = lifecycle
        self._production_alias = production_alias
        self._meta_file = meta_file
        self._attempts = attempts
        self._download = download
        self._sleep = sleep

    def labeler_for(self, model_name: str) -> PredictorLabeler:
        """A labeler from the version of `model_name` holding production."""
        version = self._lifecycle.holder(model_name, self._production_alias)
        if version is None:
            raise NoProductionModelError(
                f"no version of {model_name} holds the "
                f"{self._production_alias!r} alias; deploy one before training"
            )
        ref = CandidateRef(model_name, version)
        run_id = run_id_of(self._client, ref)
        # a dropped download is retried; a missing file, a changed meta.json or a
        # flavor with no loader fails at once (is_transient, shared with the gate)
        attempts = Retrying(
            stop=stop_after_attempt(self._attempts),
            wait=wait_exponential(multiplier=2, max=30),
            retry=retry_if_exception(is_transient),
            sleep=self._sleep,
            reraise=True,
        )
        labeler = attempts(self._load_once, ref, run_id)
        logger.info("labeling with %s v%s (run %s)", model_name, version, run_id)
        return labeler

    def _load_once(self, ref: CandidateRef, run_id: str) -> PredictorLabeler:
        # a clean folder per try; the loaded model stays in memory after it goes
        with tempfile.TemporaryDirectory() as tmp:
            predict, meta = load_version(
                self._client, self._download, ref, run_id, self._meta_file, Path(tmp)
            )
        return PredictorLabeler(predict, meta, ref.model_name, ref.version)


def labeler_source(settings: Settings) -> ProductionLabelerSource:
    """The source wired from the settings; the caller has already logged in to
    MLflow (``configure_mlflow_authentication``)."""
    client = MlflowClient()
    tags = LifecycleTags.from_settings(
        settings.mlflow, settings.comparison_gate, settings.triton_export
    )
    return ProductionLabelerSource(
        client,
        CandidateLifecycle(client, tags),
        settings.comparison_gate.production_alias,
        settings.inference.meta_file,
        settings.training_orchestration.labeler_download_attempts,
        download_artifacts,
    )

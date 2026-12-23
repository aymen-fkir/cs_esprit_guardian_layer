"""The model the training DAGs label new windows with: the version holding the
production alias in MLflow (#194), loaded the way the comparison gate loads it."""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Callable, Collection
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.tracking import MlflowClient
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from guardian_layer.ai.dataset_builder.pipeline.labeling import PredictorLabeler
from guardian_layer.mlops.exceptions import NoProductionModelError
from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.pipeline.scoring import (
    is_transient,
    load_meta,
    load_version,
)
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.helpers import run_id_of
from guardian_layer.mlops.gate.utils.schema import CandidateRef, LifecycleTags
from guardian_layer.mlops.model_loading.load import Download, download_artifacts
from guardian_layer.models.processing import ModelMeta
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
        version = self._production_version(model_name)
        ref = CandidateRef(model_name, version)
        run_id = run_id_of(self._client, ref)
        labeler = self._retrying()(self._load_once, ref, run_id)
        logger.info("labeling with %s v%s (run %s)", model_name, version, run_id)
        return labeler

    def _production_version(self, model_name: str) -> str:
        try:
            version = self._lifecycle.holder(model_name, self._production_alias)
        except MlflowException as error:
            # MLflow's basic auth answers this lookup with 403 for a missing model too
            if error.error_code != ErrorCode.Name(
                PERMISSION_DENIED
            ) or self._is_registered(model_name):
                raise
            raise NoProductionModelError(
                f"{model_name} is not registered in MLflow; "
                "register and deploy one before training"
            ) from error
        if version is None:
            raise NoProductionModelError(
                f"no version of {model_name} holds the "
                f"{self._production_alias!r} alias; deploy one before training"
            )
        return version

    def _is_registered(self, model_name: str) -> bool:
        """False only when MLflow says the model does not exist; no access is True."""
        try:
            self._client.get_registered_model(model_name)
        except MlflowException as error:
            if error.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                return False
            if error.error_code != ErrorCode.Name(PERMISSION_DENIED):
                raise
        return True

    def meta_for(self, ref: CandidateRef) -> ModelMeta:
        """The meta.json of a registered version: the training scripts take their
        keys, method, classes and window from the model that labeled the data."""
        run_id = run_id_of(self._client, ref)
        return self._retrying()(self._meta_once, run_id)

    def _retrying(self) -> Retrying:
        # a dropped download is retried; a missing file, a changed meta.json or a
        # flavor with no loader fails at once (is_transient, shared with the gate)
        return Retrying(
            stop=stop_after_attempt(self._attempts),
            wait=wait_exponential(multiplier=2, max=30),
            retry=retry_if_exception(is_transient),
            sleep=self._sleep,
            reraise=True,
        )

    def _meta_once(self, run_id: str) -> ModelMeta:
        with tempfile.TemporaryDirectory() as tmp:
            return load_meta(self._client, run_id, self._meta_file, Path(tmp))

    def _load_once(self, ref: CandidateRef, run_id: str) -> PredictorLabeler:
        # a clean folder per try; the loaded model stays in memory after it goes
        with tempfile.TemporaryDirectory() as tmp:
            predict, meta = load_version(
                self._client, self._download, ref, run_id, self._meta_file, Path(tmp)
            )
        return PredictorLabeler(predict, meta, ref.model_name, ref.version)


def label_version(
    model_names: Collection[str], versions: Collection[str], expected_model: str
) -> str:
    """The one MLflow version of `expected_model` that labeled a dataset."""
    if set(model_names) != {expected_model}:
        raise ValueError(
            f"dataset labeled by {sorted(model_names)}, expected {expected_model}"
        )
    unique = sorted(set(versions))
    if len(unique) != 1:
        raise ValueError(f"dataset mixes label-model versions {unique}")
    [version] = unique
    # MLflow versions are positive integers; older datasets carry a file hash or
    # the model name and cannot be traced to a registered version
    if not re.fullmatch(r"[1-9][0-9]*", version):
        raise ValueError(
            f"dataset labeled before #194 by version {version!r}; rebuild the dataset"
        )
    return version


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

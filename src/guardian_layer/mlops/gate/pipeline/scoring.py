"""Score the production model on the candidate's test split (#142).

Metric definitions follow infra/airflow/training/*_window_training.py, so the
production numbers are comparable with the candidate's logged ones. The model is
loaded through its MLflow flavor (mlops/model_loading), so any classic ML library
with a registered loader can be rescored; its threshold, feature columns and
classes come from the run's meta.json.
"""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    UNAUTHENTICATED,
    ErrorCode,
)
from pydantic import ValidationError
from sklearn.metrics import confusion_matrix, f1_score
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from guardian_layer.ai.inference.model import anomaly_scores, read_meta
from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.exceptions import GateInputError, ProductionScoringError
from guardian_layer.mlops.gate.pipeline.dataset import fetch_dataset
from guardian_layer.mlops.gate.utils.helpers import run_id_of
from guardian_layer.mlops.gate.utils.schema import CandidateRef, GateMetrics
from guardian_layer.mlops.model_loading.exceptions import ModelLoadingError
from guardian_layer.mlops.model_loading.load import (
    Download,
    download_artifacts,
    load_model,
)
from guardian_layer.mlops.model_loading.schema import Predictor
from guardian_layer.models.processing import ModelMeta
from guardian_layer.training.datasets.client import S3Client

META_ARTIFACT = "training/model"  # meta.json sits beside the model file
GATE_METRICS = ("f1_macro", "fpr", "model_size_mb")
# MLflow answers that a retry can't change
PERMANENT_CODES = frozenset(
    ErrorCode.Name(code)
    for code in (
        RESOURCE_DOES_NOT_EXIST,
        PERMISSION_DENIED,
        UNAUTHENTICATED,
        INVALID_PARAMETER_VALUE,
    )
)


def is_transient(error: BaseException) -> bool:
    """A failure a later try can get past: a dropped connection or a server error,
    not a missing artifact, an unreadable model or a changed meta.json."""
    if isinstance(error, (ModelLoadingError, FileNotFoundError)):
        return False
    if isinstance(error, MlflowException):
        return error.error_code not in PERMANENT_CODES
    # requests' HTTPError (an OSError) carries the response: a 4xx (missing or
    # forbidden artifact) stays the same on the next try
    status = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(status, int):
        return status >= 500
    return isinstance(error, OSError)


def load_meta(
    client: RegistryClient, run_id: str, meta_file: str, workdir: Path
) -> ModelMeta:
    """The meta.json a run logged with its model; only that one file is
    downloaded (#194)."""
    meta_path = client.download_artifacts(
        run_id, f"{META_ARTIFACT}/{meta_file}", str(workdir / "meta")
    )
    return read_meta(Path(meta_path).parent)


def load_version(
    client: RegistryClient,
    download: Download,
    ref: CandidateRef,
    run_id: str,
    meta_file: str,
    workdir: Path,
) -> tuple[Predictor, ModelMeta]:
    """A registered version's predictor and its run's meta.json (#142, #194).

    Only meta.json is downloaded from the run: the weights come from
    ``models:/``, so the run's copy of the model file is never needed.
    """
    meta = load_meta(client, run_id, meta_file, workdir)
    model_dir = download(f"models:/{ref.model_name}/{ref.version}", workdir / "model")
    return load_model(model_dir).model.predict, meta


def load_test_split(
    path: Path, keys: tuple[str, ...], classes: tuple[str, ...]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Test rows as (features in `keys` order, class indices; 0 = normal)."""
    columns = [f"feat_{key}" for key in keys]
    frame = pl.read_parquet(path).filter(pl.col("split") == "test")
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise GateInputError(f"dataset {path.name} lacks columns {missing}")
    label_to_index = {name: index for index, name in enumerate(("normal", *classes))}
    labels = frame.get_column("label").to_list()
    unknown = sorted(set(labels) - set(label_to_index))
    if unknown:
        raise GateInputError(f"dataset {path.name} has unknown labels {unknown}")
    # float32: what model loaders predict on (XGBoost computes in float32 anyway)
    features = frame.select(columns).to_numpy().astype(np.float32)
    indices = np.asarray([label_to_index[label] for label in labels], dtype=np.int64)
    return features, indices


def score(
    predict: Predictor,
    meta: ModelMeta,
    features: npt.NDArray[np.float32],
    labels: npt.NDArray[np.int64],
) -> tuple[float, float]:
    """(f1_macro, fpr) on the rows, as the training scripts compute them."""
    scores, anomaly_classes = anomaly_scores(predict(features))
    predictions = np.where(scores > meta.threshold, anomaly_classes, 0)
    f1 = f1_score(
        labels,
        predictions,
        labels=list(range(len(meta.classes) + 1)),
        average="macro",
        zero_division=0,  # pyright: ignore[reportArgumentType]  # stubs say str; sklearn takes 0
    )
    tn, fp, _, _ = confusion_matrix(
        labels > 0, predictions > 0, labels=[False, True]
    ).ravel()
    if fp + tn == 0:
        raise GateInputError("test split has no normal rows; fpr is undefined")
    return float(f1), float(fp / (fp + tn))


def logged_metrics(client: RegistryClient, run_id: str) -> GateMetrics:
    metrics = client.get_run(run_id).data.metrics
    missing = [name for name in GATE_METRICS if name not in metrics]
    if missing:
        raise GateInputError(f"run {run_id} did not log {missing}")
    values = {name: float(metrics[name]) for name in GATE_METRICS}
    try:
        return GateMetrics(**values)
    except ValidationError as error:
        bad = sorted(name for name, value in values.items() if not math.isfinite(value))
        raise GateInputError(f"run {run_id} logged non-finite {bad}") from error


class ProductionScorer:
    def __init__(
        self,
        client: RegistryClient,
        s3: S3Client,
        cache_dir: Path,
        attempts: int,
        meta_file: str,
        download: Download = download_artifacts,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._s3 = s3
        self._cache_dir = cache_dir
        self._attempts = attempts
        self._meta_file = meta_file
        self._download = download
        self._sleep = sleep

    def metrics(
        self, production: CandidateRef, dataset_uri: str, dataset_hash: str
    ) -> GateMetrics:
        # a bad candidate dataset stops the gate: these errors are not wrapped
        dataset = fetch_dataset(self._s3, dataset_uri, dataset_hash, self._cache_dir)
        run_id = run_id_of(self._client, production)
        size = logged_metrics(self._client, run_id).model_size_mb
        # a dropped download is retried; anything else, or running out of tries,
        # fails the gate: comparing against production's logged metrics would
        # measure the two models on different datasets (review on #180)
        attempts = Retrying(
            stop=stop_after_attempt(self._attempts),
            wait=wait_exponential(multiplier=2, max=30),
            retry=retry_if_exception(is_transient),
            sleep=self._sleep,
            reraise=True,
        )
        try:
            f1, fpr = attempts(self._rescore_once, production, run_id, dataset)
        # download (MlflowException, OSError), a missing meta key (KeyError), a
        # changed feature or class list (ValueError), a flavor with no loader or an
        # unreadable model file (ModelLoadingError): production can't be rescored
        except (
            MlflowException,
            OSError,
            KeyError,
            ValueError,
            GateInputError,
            ModelLoadingError,
        ) as error:
            raise ProductionScoringError(
                f"{production.model_name} v{production.version} could not be "
                f"scored on {dataset_uri}: {error}"
            ) from error
        return GateMetrics(f1_macro=f1, fpr=fpr, model_size_mb=size)

    def _rescore_once(
        self, production: CandidateRef, run_id: str, dataset: Path
    ) -> tuple[float, float]:
        with tempfile.TemporaryDirectory() as tmp:  # a clean folder per try
            return self._rescore(production, run_id, dataset, Path(tmp))

    def _rescore(
        self, production: CandidateRef, run_id: str, dataset: Path, workdir: Path
    ) -> tuple[float, float]:
        predict, meta = load_version(
            self._client, self._download, production, run_id, self._meta_file, workdir
        )
        features, labels = load_test_split(
            dataset, meta.keys, tuple(str(name) for name in meta.classes)
        )
        return score(predict, meta, features, labels)

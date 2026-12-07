"""After a load: the new version answers like MLflow did, and is all that is served.

Same sample and tolerance #144 validated the export with (spec §3.4 step 8).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from guardian_layer.mlops.deploy.client import TritonApi
from guardian_layer.mlops.deploy.exceptions import HealthCheckError
from guardian_layer.mlops.deploy.utils.helpers import ready_versions
from guardian_layer.mlops.deploy.utils.schema import FetchedExport
from guardian_layer.mlops.triton.exceptions import PredictionMismatchError
from guardian_layer.mlops.triton.pipeline.compare import PredictionComparer
from guardian_layer.mlops.triton.pipeline.sample import FEATURE_PREFIX
from guardian_layer.mlops.triton.schema import Comparison
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

PROBA_PREFIX = "proba_"


def proba_index(column: str) -> int:
    """proba_10 sorts after proba_9."""
    return int(column.removeprefix(PROBA_PREFIX))


class HealthChecker:
    def __init__(self, triton: TritonApi, max_batch_size: int) -> None:
        self.triton = triton
        self.max_batch_size = max_batch_size

    def check(self, model_name: str, version: str, export: FetchedExport) -> Comparison:
        sample = pl.read_parquet(export.sample_file())
        features = (
            sample.select(c for c in sample.columns if c.startswith(FEATURE_PREFIX))
            .to_numpy()
            .astype(np.float32)
        )
        probas = sorted(
            (c for c in sample.columns if c.startswith(PROBA_PREFIX)),
            key=proba_index,
        )
        expected = sample.select(probas).to_numpy().astype(np.float32)
        actual = self.triton.infer(
            model_name, features, self.max_batch_size, version=version
        )
        try:
            comparison = PredictionComparer(export.atol).compare(expected, actual)
        except PredictionMismatchError as error:
            raise HealthCheckError(
                f"{model_name} v{version} answers unlike MLflow: {error}"
            ) from error
        served = ready_versions(self.triton.repository_index(), model_name)
        if served != [version]:
            raise HealthCheckError(
                f"{model_name}: only v{version} should be READY, Triton serves {served}"
            )
        return comparison

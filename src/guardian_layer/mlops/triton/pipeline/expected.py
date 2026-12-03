"""The sample and the expected answers, so #145 can re-check its Triton (#144)."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from guardian_layer.mlops.triton.schema import ExportSample


class ExpectedResults:
    """Features, one probability column per class, the top class and the label."""

    def write(
        self,
        sample: ExportSample,
        probabilities: npt.NDArray[np.float32],
        path: Path,
    ) -> None:
        features = [
            pl.Series(name, sample.features[:, i], dtype=pl.Float32)
            for i, name in enumerate(sample.feature_names)
        ]
        classes = [
            pl.Series(f"proba_{i}", probabilities[:, i], dtype=pl.Float32)
            for i in range(probabilities.shape[1])
        ]
        predicted = pl.Series(
            "predicted_class", probabilities.argmax(axis=1), dtype=pl.Int32
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            [*features, *classes, predicted, sample.labels.alias("label")]
        ).write_parquet(path)

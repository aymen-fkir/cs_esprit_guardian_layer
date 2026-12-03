"""Loader for models logged with mlflow.xgboost (#144)."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from guardian_layer.mlops.triton.exceptions import (
    UnsupportedFlavorError,
    UnsupportedModelFormatError,
)
from guardian_layer.mlops.triton.factory import LoaderFactory
from guardian_layer.mlops.triton.interface.loader import ModelLoader
from guardian_layer.mlops.triton.pipeline.formats import triton_format
from guardian_layer.mlops.triton.schema import LoadedModel, ModelFile
from mlflow import xgboost as mlflow_xgboost


@LoaderFactory.register("xgboost")
class XGBoostLoader(ModelLoader):
    """An XGBoost classifier in a format the Triton FIL backend serves."""

    def load(self, model_dir: Path, flavor: Mapping[str, Any]) -> LoadedModel:
        model_format = str(flavor["model_format"])
        triton_format(model_format)  # unsupported format: fail before loading
        path = model_dir / str(flavor["data"])
        classifier = self.classifier(model_dir, path)
        file = ModelFile(
            path=path,
            model_format=model_format,
            num_feature=int(classifier.get_booster().num_features()),
            num_class=int(classifier.n_classes_),
        )
        return LoadedModel(file=file, predict=classifier.predict_proba)

    def classifier(self, model_dir: Path, path: Path) -> XGBClassifier:
        try:
            model = mlflow_xgboost.load_model(str(model_dir))
        except XGBoostError as error:
            raise UnsupportedModelFormatError(
                f"XGBoost cannot read {path.name}: {error}"
            ) from error
        if not isinstance(model, XGBClassifier):
            raise UnsupportedFlavorError(
                f"expected an XGBClassifier, got {type(model).__name__}"
            )
        return model

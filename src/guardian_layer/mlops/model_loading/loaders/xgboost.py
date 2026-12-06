"""Loader for models logged with mlflow.xgboost."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from guardian_layer.mlops.model_loading.exceptions import (
    UnreadableModelError,
    UnsupportedFlavorError,
)
from guardian_layer.mlops.model_loading.factory import LoaderFactory
from guardian_layer.mlops.model_loading.interface.loader import ModelLoader
from guardian_layer.mlops.model_loading.schema import LoadedModel, ModelFile
from mlflow import xgboost as mlflow_xgboost


@LoaderFactory.register("xgboost")
class XGBoostLoader(ModelLoader):
    """An XGBoost classifier, with its class probabilities."""

    def load(self, model_dir: Path, flavor: Mapping[str, Any]) -> LoadedModel:
        model_format = str(flavor["model_format"])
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
            raise UnreadableModelError(
                f"XGBoost cannot read {path.name}: {error}"
            ) from error
        if not isinstance(model, XGBClassifier):
            raise UnsupportedFlavorError(
                f"expected an XGBClassifier, got {type(model).__name__}"
            )
        return model

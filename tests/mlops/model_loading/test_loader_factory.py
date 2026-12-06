"""LoaderFactory: one model loader per MLflow flavor (PR #177 review)."""

from pathlib import Path
from typing import Any

import pytest

from guardian_layer.mlops.model_loading.exceptions import UnsupportedFlavorError
from guardian_layer.mlops.model_loading.factory import LoaderFactory
from guardian_layer.mlops.model_loading.interface.loader import ModelLoader
from guardian_layer.mlops.model_loading.loaders.xgboost import XGBoostLoader
from guardian_layer.mlops.model_loading.schema import LoadedModel


class OtherLoader(ModelLoader):
    def load(self, model_dir: Path, flavor: dict[str, Any]) -> LoadedModel:
        raise NotImplementedError


def test_create_known_flavor_returns_xgboost_loader() -> None:
    assert isinstance(LoaderFactory.create("xgboost"), XGBoostLoader)


def test_names_list_registered_flavors() -> None:
    assert "xgboost" in LoaderFactory.names()


def test_unknown_flavor_lists_known() -> None:
    with pytest.raises(UnsupportedFlavorError, match="xgboost"):
        LoaderFactory.create("sklearn")


def test_duplicate_name_rejected() -> None:
    with pytest.raises(ValueError, match="xgboost"):
        LoaderFactory.register("xgboost")(OtherLoader)
    assert LoaderFactory.registry["xgboost"] is XGBoostLoader

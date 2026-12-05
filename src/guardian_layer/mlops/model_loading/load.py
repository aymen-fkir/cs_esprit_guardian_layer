"""Download a registered model and load it through its flavor's loader."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import mlflow.artifacts
from mlflow.models import Model

from guardian_layer.mlops.model_loading.exceptions import UnsupportedFlavorError
from guardian_layer.mlops.model_loading.factory import LoaderFactory
from guardian_layer.mlops.model_loading.schema import FlavorModel
from guardian_layer.utils.helpers import require_text

Download = Callable[[str, Path], Path]
FLAVOR_FIELDS = ("data", "model_format")


def download_artifacts(uri: str, dst: Path) -> Path:
    """MLflow's downloader; injected so tests need no server."""
    return Path(
        mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(dst))
    )


def model_flavor(model_dir: Path) -> tuple[str, Mapping[str, Any]]:
    """The first flavor in the MLmodel file that has a registered loader."""
    flavors = Model.load(str(model_dir / "MLmodel")).flavors
    known = LoaderFactory.names()
    name = next((flavor for flavor in flavors if flavor in known), None)
    if name is None:
        raise UnsupportedFlavorError(
            f"{model_dir.name} has flavors {sorted(flavors)}, none with a "
            f"loader (known: {known})"
        )
    flavor = flavors[name]
    for field in FLAVOR_FIELDS:
        require_text(
            flavor.get(field),
            UnsupportedFlavorError(f"{name} flavor has no {field!r} entry"),
        )
    return name, flavor


def load_model(model_dir: Path) -> FlavorModel:
    """The model in a downloaded MLflow model folder, loaded by its flavor."""
    name, flavor = model_flavor(model_dir)
    return FlavorModel(name, LoaderFactory.create(name).load(model_dir, flavor))

"""MLflow model-registry operations."""

from __future__ import annotations

from mlflow.tracking import MlflowClient

import mlflow
from guardian_layer.models import ApprovalStatus
from guardian_layer.utils.config import get_settings


def register_unchecked(model_uri: str, model_name: str) -> str:
    approval_tag = get_settings().mlflow.approval_tag
    tags = {approval_tag: ApprovalStatus.UNCHECKED.value}
    try:
        registered = mlflow.register_model(model_uri, model_name, tags=tags)
    except TypeError:
        registered = mlflow.register_model(model_uri, model_name)
        MlflowClient().set_model_version_tag(
            model_name,
            str(registered.version),
            approval_tag,
            ApprovalStatus.UNCHECKED.value,
        )
    version = str(registered.version)
    registered_version = MlflowClient().get_model_version(model_name, version)
    if registered_version.tags.get(approval_tag) != ApprovalStatus.UNCHECKED.value:
        raise RuntimeError(
            f"Registered model {model_name} version {version} is not tagged unchecked."
        )
    return version

"""End-to-end check of the MLflow server (#138).

As the `airflow` user it creates a run, logs params, metrics, a plot and a tiny
scikit-learn model, registers the model with an alias and a pending approval tag,
then reads everything back. The registered model is deleted at the end, even on
failure, so nothing is left for reviewers or the gate/deploy stages to pick up; the
run itself stays visible in the UI.

Run: uv run python -m guardian_layer.mlops.smoke_test
The server URL and login come from MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and
MLFLOW_TRACKING_PASSWORD (see docs/mlflow-setup.md).
"""

import tempfile
from pathlib import Path

import mlflow.artifacts
import numpy as np
from matplotlib.figure import Figure
from mlflow.exceptions import MlflowException
from mlflow.models.model import ModelInfo
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.sklearn import load_model, log_model
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

import mlflow
from guardian_layer.mlops.exceptions import SmokeTestError
from guardian_layer.models import ApprovalStatus
from guardian_layer.utils.config import MLflowSettings, get_settings
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


def create_run(client: MlflowClient, experiment_name: str) -> str:
    """Start a run in `experiment_name`, creating the experiment the first time."""
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(experiment_name)
    )
    run_id: str = client.create_run(experiment_id).info.run_id
    logger.info("Created run %s in experiment %s", run_id, experiment_name)
    return run_id


def log_params_and_metrics(client: MlflowClient, run_id: str) -> None:
    client.log_param(run_id, "model", "logistic_regression")
    client.log_param(run_id, "purpose", "smoke-test")
    for step, loss in enumerate((0.9, 0.5, 0.2)):
        client.log_metric(run_id, "loss", loss, step=step)
    logger.info("Logged params and metrics on run %s", run_id)


def log_plot(client: MlflowClient, run_id: str) -> None:
    # Figure without pyplot: no GUI backend needed
    figure = Figure()
    axes = figure.add_subplot()
    axes.plot([0, 1, 2], [0.9, 0.5, 0.2])
    axes.set_title("smoke-test loss")
    client.log_figure(run_id, figure, "plots/loss.png")
    logger.info("Logged plot on run %s", run_id)


def log_test_model(run_id: str) -> str:
    """Train a tiny model on fixed data, log it on the run, return its URI."""
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    labels = np.array([0, 0, 1, 1])
    model = LogisticRegression().fit(features, labels)
    model_info: ModelInfo | None = None
    with mlflow.start_run(run_id=run_id):
        model_info = log_model(model, name="model")
    if model_info is None:
        raise SmokeTestError(f"logging the model on run {run_id} returned nothing")
    logger.info("Logged model %s", model_info.model_uri)
    return model_info.model_uri


def register_test_model(
    client: MlflowClient,
    model_uri: str,
    model_name: str,
    alias: str,
    approval_tag: str,
) -> str:
    """Register the model, point `alias` at it and mark it pending approval."""
    version: str = str(mlflow.register_model(model_uri, model_name).version)
    client.set_registered_model_alias(model_name, alias, version)
    client.set_model_version_tag(
        model_name, version, approval_tag, ApprovalStatus.PENDING.value
    )
    logger.info("Registered %s version %s as @%s", model_name, version, alias)
    return version


def check_test_model(
    client: MlflowClient, model_name: str, alias: str, approval_tag: str
) -> None:
    """Read the model back through the registry; raise SmokeTestError if anything
    the earlier steps wrote is missing or wrong."""
    version = client.get_model_version_by_alias(model_name, alias)
    tag = version.tags.get(approval_tag)
    if tag != ApprovalStatus.PENDING:
        raise SmokeTestError(f"{model_name}@{alias} has {approval_tag}={tag!r}")

    model_uri = f"models:/{model_name}@{alias}"
    model = load_model(model_uri)
    if model is None:
        raise SmokeTestError(f"{model_uri} could not be loaded")
    predicted = model.predict(np.array([[0.0], [3.0]])).tolist()
    if predicted != [0, 1]:
        raise SmokeTestError(f"{model_uri} predicted {predicted}, expected [0, 1]")

    with tempfile.TemporaryDirectory() as download_dir:
        local = mlflow.artifacts.download_artifacts(model_uri, dst_path=download_dir)
        if not any(Path(local).iterdir()):
            raise SmokeTestError(f"{model_uri} downloaded no artifacts")
    logger.info("Read back %s version %s", model_name, version.version)


def delete_test_model(client: MlflowClient, model_name: str) -> None:
    try:
        client.delete_registered_model(model_name)
        logger.info("Deleted registered model %s", model_name)
    except MlflowException as error:
        # only "never registered" (an earlier step failed) is fine; anything else
        # would leave a pending test model for the gate and deploy stages
        if error.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            raise
        logger.info("No registered model %s to delete", model_name)


def run_smoke_test(client: MlflowClient, settings: MLflowSettings) -> str:
    """Run every step in order and return the run id; the registered model is
    deleted whatever happens."""
    run_id = create_run(client, settings.experiment_name)
    try:
        log_params_and_metrics(client, run_id)
        log_plot(client, run_id)
        model_uri = log_test_model(run_id)
        register_test_model(
            client,
            model_uri,
            settings.model_name,
            settings.alias,
            settings.approval_tag,
        )
        check_test_model(
            client, settings.model_name, settings.alias, settings.approval_tag
        )
    finally:
        delete_test_model(client, settings.model_name)
    return run_id


def main() -> int:
    try:
        run_id = run_smoke_test(MlflowClient(), get_settings().mlflow)
    except (SmokeTestError, MlflowException) as error:
        logger.error("MLflow smoke test failed: %s", error)
        return 1
    logger.info("MLflow smoke test passed (run %s)", run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

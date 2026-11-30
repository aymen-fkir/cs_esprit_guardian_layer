"""Verification of MLflow run contents."""

from __future__ import annotations

from pathlib import PurePosixPath

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.publishing.validation import (
    REQUIRED_ARTIFACTS,
    REQUIRED_METRICS,
)
from guardian_layer.mlops.schema import RunSpec


def logged_artifact_paths(client: MlflowClient, run_id: str) -> set[str]:
    paths: set[str] = set()

    def visit(path: str | None = None) -> None:
        for artifact in client.list_artifacts(run_id, path):
            artifact_path = PurePosixPath(artifact.path)
            if artifact.is_dir:
                visit(artifact.path)
            else:
                paths.add(artifact_path.as_posix())

    visit()
    return paths


def verify_run(client: MlflowClient, run_id: str, spec: RunSpec) -> None:
    run = client.get_run(run_id)
    parameters = {
        "horizon": spec.horizon,
        **{
            f"split_{name}_rows": spec.split_sizes[name]
            for name in ("train", "val", "test")
        },
        **{
            f"hyperparameter_{name}": value
            for name, value in spec.hyperparameters.items()
        },
    }
    tags = {
        str(name): str(value)
        for name, value in (spec.tags or {}).items()
    }
    missing_metrics = sorted(REQUIRED_METRICS - run.data.metrics.keys())
    missing_params = sorted(parameters.keys() - run.data.params.keys())
    missing_tags = sorted(
        name for name, value in tags.items() if run.data.tags.get(name) != value
    )
    required_artifact_paths = {
        (PurePosixPath("training") / artifact).as_posix()
        for artifact in REQUIRED_ARTIFACTS
    }
    missing_artifacts = sorted(
        required_artifact_paths - logged_artifact_paths(client, run_id)
    )
    if missing_metrics or missing_params or missing_tags or missing_artifacts:
        raise RuntimeError(
            "MLflow run is missing required data: "
            f"metrics={missing_metrics}, params={missing_params}, "
            f"tags={missing_tags}, artifacts={missing_artifacts}"
        )

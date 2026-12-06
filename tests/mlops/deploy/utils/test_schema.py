"""DeployTarget: one environment's settings, and the models it may serve."""

from pathlib import Path

import pytest

from guardian_layer.mlops.deploy.exceptions import DeployInputError
from guardian_layer.mlops.deploy.utils.schema import DeployTarget
from guardian_layer.utils.config import TritonDeploySettings


def test_from_settings_reads_environment() -> None:
    target = DeployTarget.from_settings("staging", TritonDeploySettings())
    assert target == DeployTarget(
        "staging",
        "http://triton-staging:8000",
        Path("/triton/staging"),
        "staging/",
        ("staging_short_window",),
    )


def test_unknown_environment_is_refused() -> None:
    with pytest.raises(DeployInputError, match="qa"):
        DeployTarget.from_settings("qa", TritonDeploySettings())


def test_target_require_refuses_other_env_model() -> None:
    target = DeployTarget.from_settings("staging", TritonDeploySettings())
    target.require("staging_short_window")
    with pytest.raises(DeployInputError, match="short_window"):
        target.require("short_window")

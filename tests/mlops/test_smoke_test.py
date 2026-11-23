"""The MLflow smoke test's own logic, with a fake client: no server needed (#138)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED, RESOURCE_DOES_NOT_EXIST
from mlflow.tracking import MlflowClient

from guardian_layer.mlops import smoke_test
from guardian_layer.mlops.exceptions import SmokeTestError
from guardian_layer.utils.config import MLflowSettings

RUN_ID = "run-123"
VERSION = "4"


@pytest.fixture
def client() -> MagicMock:
    fake = MagicMock(spec=MlflowClient)
    fake.get_model_version_by_alias.return_value = SimpleNamespace(
        version=VERSION, tags={"approval_status": "pending"}
    )
    return fake


@pytest.fixture
def no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    # the steps that call MLflow's fluent API, which a fake client can't cover
    monkeypatch.setattr(smoke_test, "create_run", lambda client, name: RUN_ID)
    monkeypatch.setattr(smoke_test, "log_test_model", lambda run_id: "models:/m-1")
    monkeypatch.setattr(
        smoke_test, "register_test_model", lambda *args, **kwargs: VERSION
    )


def fail_check(*args: object, **kwargs: object) -> None:
    raise SmokeTestError("model check failed")


def test_run_smoke_test_deletes_model_when_check_fails(
    client: MagicMock, no_server: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke_test, "check_test_model", fail_check)

    with pytest.raises(SmokeTestError):
        smoke_test.run_smoke_test(client, MLflowSettings())

    client.delete_registered_model.assert_called_once_with("smoke-test-model")


def test_run_smoke_test_deletes_model_on_success(
    client: MagicMock, no_server: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke_test, "check_test_model", lambda *args: None)

    assert smoke_test.run_smoke_test(client, MLflowSettings()) == RUN_ID
    client.delete_registered_model.assert_called_once_with("smoke-test-model")


def test_register_sets_alias_and_pending_tag(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        smoke_test.mlflow,
        "register_model",
        lambda model_uri, name: SimpleNamespace(version=VERSION),
    )

    version = smoke_test.register_test_model(
        client, "models:/m-1", "smoke-test-model", "smoke", "approval_status"
    )

    assert version == VERSION
    client.set_registered_model_alias.assert_called_once_with(
        "smoke-test-model", "smoke", VERSION
    )
    client.set_model_version_tag.assert_called_once_with(
        "smoke-test-model", VERSION, "approval_status", "pending"
    )


def test_check_raises_when_tag_is_not_pending(client: MagicMock) -> None:
    client.get_model_version_by_alias.return_value = SimpleNamespace(
        version=VERSION, tags={"approval_status": "approved"}
    )

    with pytest.raises(SmokeTestError):
        smoke_test.check_test_model(
            client, "smoke-test-model", "smoke", "approval_status"
        )


def test_delete_ignores_a_model_that_was_never_registered(client: MagicMock) -> None:
    client.delete_registered_model.side_effect = MlflowException(
        "not found", error_code=RESOURCE_DOES_NOT_EXIST
    )

    smoke_test.delete_test_model(client, "smoke-test-model")


def test_delete_failure_is_not_swallowed(client: MagicMock) -> None:
    # a pending test model left behind could reach the gate and deploy stages
    client.delete_registered_model.side_effect = MlflowException(
        "forbidden", error_code=PERMISSION_DENIED
    )

    with pytest.raises(MlflowException):
        smoke_test.delete_test_model(client, "smoke-test-model")

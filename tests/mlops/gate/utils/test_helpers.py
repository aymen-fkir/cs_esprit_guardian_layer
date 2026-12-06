from __future__ import annotations

import pytest

from gate.fakes import FakeRegistry
from guardian_layer.mlops.gate.exceptions import GateInputError
from guardian_layer.mlops.gate.utils.helpers import review_link, run_id_of
from guardian_layer.mlops.gate.utils.schema import CandidateRef

REF = CandidateRef("guardian-short", "3")


def test_run_id_of_returns_the_version_run() -> None:
    registry = FakeRegistry()
    registry.add_version(REF.model_name, REF.version, {}, run_id="run-9")
    assert run_id_of(registry, REF) == "run-9"


@pytest.mark.parametrize("run_id", [None, ""])
def test_run_id_of_without_a_run_raises(run_id: str | None) -> None:
    registry = FakeRegistry()
    registry.add_version(REF.model_name, REF.version, {})
    registry.version_runs[(REF.model_name, REF.version)] = run_id  # type: ignore[assignment]
    with pytest.raises(GateInputError):
        run_id_of(registry, REF)


def test_review_link_uses_ui_url() -> None:
    assert (
        review_link("http://mlflow.example/", REF)
        == "http://mlflow.example/#/models/guardian-short/versions/3"
    )

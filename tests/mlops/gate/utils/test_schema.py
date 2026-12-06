from __future__ import annotations

import pytest

from guardian_layer.mlops.gate.exceptions import GateInputError
from guardian_layer.mlops.gate.utils.schema import CandidateRef


def test_candidate_ref_accepts_a_numbered_version() -> None:
    assert CandidateRef("guardian-short", "12").version == "12"


@pytest.mark.parametrize(
    ("model_name", "version"),
    [("", "1"), ("m", ""), ("m", "0"), ("m", "latest"), ("m", "-1"), ("m", "²")],
)
def test_candidate_ref_rejects_bad_inputs(model_name: str, version: str) -> None:
    with pytest.raises(GateInputError):
        CandidateRef(model_name, version)

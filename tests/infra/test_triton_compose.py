"""docker-compose.mlops.yml: the validation Triton #144 loads exports into, checked
without running Docker."""

from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root

MLOPS_FILE = "docker-compose.mlops.yml"


@pytest.fixture(scope="module")
def triton() -> dict[str, Any]:
    root = find_project_root()
    assert root is not None
    mlops = yaml.safe_load((root / MLOPS_FILE).read_text(encoding="utf-8"))
    return mlops["services"]["triton-validate"]


def command(triton: dict[str, Any]) -> str:
    raw = triton["command"]
    return raw if isinstance(raw, str) else " ".join(raw)


def test_triton_image_pinned_from_nvcr(triton: dict[str, Any]) -> None:
    image: str = triton["image"]
    assert image.startswith("nvcr.io/nvidia/tritonserver:")
    assert image.endswith("-py3")


def test_explicit_model_control(triton: dict[str, Any]) -> None:
    assert "--model-control-mode=explicit" in command(triton)
    assert "--model-repository=/models" in command(triton)


def test_only_http_port_on_localhost(triton: dict[str, Any]) -> None:
    # host port 8010 avoids colliding with production Triton (#145) on 8000-8002
    assert triton["ports"] == ["127.0.0.1:8010:8000"]


def test_no_volumes(triton: dict[str, Any]) -> None:
    # models arrive inside the load request; nothing is shared with the exporter
    assert "volumes" not in triton


def test_healthcheck_hits_ready(triton: dict[str, Any]) -> None:
    assert "/v2/health/ready" in " ".join(triton["healthcheck"]["test"])


def test_on_shared_backend(triton: dict[str, Any]) -> None:
    assert triton["networks"] == ["shared-backend"]


def test_has_memory_limit(triton: dict[str, Any]) -> None:
    assert triton["mem_limit"]


def test_starts_only_with_its_profile(triton: dict[str, Any]) -> None:
    # lead on #144: "service started only when an export runs"; the caller starts it
    assert triton["profiles"] == ["triton-validate"]
    assert triton["restart"] == "no"

"""compose/services/compose.triton.yml:
    the validation Triton #144 loads exports into and
the serving Tritons #145 deploys to, checked without running Docker."""

from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root

TRITON_FILE = "compose/services/compose.triton.yml"


# serving service -> (its repository volume, its host ports)
SERVING = {
    "triton": (
        "triton_repository",
        ["127.0.0.1:8000:8000", "127.0.0.1:8001:8001", "127.0.0.1:8002:8002"],
    ),
    "triton-staging": ("triton_repository_staging", ["127.0.0.1:8020:8000"]),
}


@pytest.fixture(scope="module")
def mlops() -> dict[str, Any]:
    root = find_project_root()
    assert root is not None
    return yaml.safe_load((root / TRITON_FILE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def triton(mlops: dict[str, Any]) -> dict[str, Any]:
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


@pytest.mark.parametrize("name", list(SERVING))
def test_serving_triton(mlops: dict[str, Any], name: str) -> None:
    service = mlops["services"][name]
    volume, ports = SERVING[name]
    assert service["image"] == "nvcr.io/nvidia/tritonserver:26.10-py3"
    for flag in (
        "--model-repository=/models",
        "--model-control-mode=explicit",
        "--disable-auto-complete-config",
        # explicit mode loads nothing at start; this reloads what the volume holds
        "--load-model=*",
        # one broken model folder (a killed first deploy) must not stop the rest
        "--exit-on-error=false",
    ):
        assert flag in command(service)
    assert service["volumes"] == [f"{volume}:/models:ro"]
    assert service["ports"] == ports
    assert service["mem_limit"] == "2g"
    assert "/v2/health/ready" in " ".join(service["healthcheck"]["test"])
    assert service["networks"] == ["shared-backend"]
    # the deploy DAG's task containers mount the volume by this name
    assert mlops["volumes"][volume] == {"name": volume}


def test_production_triton_always_runs(mlops: dict[str, Any]) -> None:
    service = mlops["services"]["triton"]
    assert service["restart"] == "unless-stopped"
    assert "profiles" not in service


def test_staging_triton_starts_only_with_its_profile(mlops: dict[str, Any]) -> None:
    service = mlops["services"]["triton-staging"]
    assert service["profiles"] == ["triton-staging"]
    assert service["restart"] == "no"


def test_repository_init_gives_both_volumes_to_the_training_user(
    mlops: dict[str, Any],
) -> None:
    init = mlops["services"]["triton-repository-init"]
    assert init["restart"] == "no"
    assert {mount.split(":")[0] for mount in init["volumes"]} == {
        "triton_repository",
        "triton_repository_staging",
    }
    script = "\n".join(init["command"])
    targets = [mount.split(":")[1] for mount in init["volumes"]]
    assert f"chown -R 10001:0 {' '.join(targets)}" in script


def _include_paths(compose_data: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for inc in compose_data.get("include", []):
        if isinstance(inc, dict):
            raw_paths = inc.get("path", [])
            paths.extend([raw_paths] if isinstance(raw_paths, str) else list(raw_paths))
        else:
            paths.append(inc)
    return paths


def test_root_compose_includes_triton() -> None:
    root = find_project_root()
    assert root is not None
    for filename in ("docker-compose.dev.yml", "docker-compose.prod.yml"):
        raw = yaml.safe_load((root / filename).read_text(encoding="utf-8"))
        assert TRITON_FILE in _include_paths(raw), filename


def test_triton_uses_shared_network(mlops: dict[str, Any]) -> None:
    assert mlops["networks"]["shared-backend"]["external"] is True

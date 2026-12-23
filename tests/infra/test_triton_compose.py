"""compose/services/compose.triton-production.yml and compose.triton-staging.yml:
the validation Triton #144 loads exports into and
the serving Tritons #145 deploys to, checked without running Docker."""

from typing import Any

import pytest
import yaml

from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

TRITON_PRODUCTION_FILE = "compose/services/compose.triton-production.yml"
TRITON_STAGING_FILE = "compose/services/compose.triton-staging.yml"


# serving service -> (compose file key, repository volume, host ports)
SERVING = {
    "triton": (
        "production",
        "triton_repository",
        ["127.0.0.1:8000:8000", "127.0.0.1:8001:8001", "127.0.0.1:8002:8002"],
    ),
    "triton-staging": (
        "staging",
        "triton_repository_staging",
        ["127.0.0.1:8020:8000"],
    ),
}


@pytest.fixture(scope="module")
def triton_production() -> dict[str, Any]:
    root = find_project_root()
    assert root is not None
    return yaml.safe_load((root / TRITON_PRODUCTION_FILE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def triton_staging() -> dict[str, Any]:
    root = find_project_root()
    assert root is not None
    return yaml.safe_load((root / TRITON_STAGING_FILE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def triton(triton_staging: dict[str, Any]) -> dict[str, Any]:
    return triton_staging["services"]["triton-validate"]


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
def test_serving_triton(
    triton_production: dict[str, Any],
    triton_staging: dict[str, Any],
    name: str,
) -> None:
    target, volume, ports = SERVING[name]
    compose_doc = triton_production if target == "production" else triton_staging
    service = compose_doc["services"][name]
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
    assert service["mem_limit"] == "1g"
    assert "/v2/health/ready" in " ".join(service["healthcheck"]["test"])
    assert service["networks"] == ["shared-backend"]
    # the deploy DAG's task containers mount the volume by this name
    assert compose_doc["volumes"][volume] == {"name": volume}


def test_production_triton_always_runs(triton_production: dict[str, Any]) -> None:
    service = triton_production["services"]["triton"]
    assert service["restart"] == "unless-stopped"
    assert "profiles" not in service


def test_staging_triton_starts_only_with_its_profile(
    triton_staging: dict[str, Any],
) -> None:
    service = triton_staging["services"]["triton-staging"]
    assert service["profiles"] == ["triton-staging"]
    assert service["restart"] == "no"


def test_repository_init_gives_both_volumes_to_the_training_user(
    triton_production: dict[str, Any],
    triton_staging: dict[str, Any],
) -> None:
    expected = (
        (
            triton_production["services"]["triton-repository-init-production"],
            "triton_repository",
        ),
        (
            triton_staging["services"]["triton-repository-init-staging"],
            "triton_repository_staging",
        ),
    )
    for init, volume in expected:
        assert init["restart"] == "no"
        assert {mount.split(":")[0] for mount in init["volumes"]} == {volume}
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
        assert TRITON_PRODUCTION_FILE in _include_paths(raw), filename


def test_triton_uses_shared_network(
    triton_production: dict[str, Any],
    triton_staging: dict[str, Any],
) -> None:
    assert triton_production["networks"]["shared-backend"]["external"] is True
    assert triton_staging["networks"]["shared-backend"]["external"] is True


def test_flink_reads_the_production_triton_repository_read_only() -> None:
    # #194: Flink takes its thresholds from the meta.json beside the served model
    root = find_project_root()
    assert root is not None
    processing = yaml.safe_load(
        (root / "compose/services/compose.processing.yml").read_text(encoding="utf-8")
    )
    dev = yaml.safe_load(
        (root / "compose/env/processing.dev.yml").read_text(encoding="utf-8")
    )
    served = get_settings().triton_deploy.environments["production"].repository_path
    assert (
        f"triton_repository:{served}:ro"
        in processing["services"]["taskmanager"]["volumes"]
    )
    assert processing["volumes"]["triton_repository"] == {"name": "triton_repository"}
    # dev Triton serves the local folder, so dev Flink reads the same one
    assert (
        f"../../triton_repository:{served}:ro"
        in dev["services"]["taskmanager"]["volumes"]
    )

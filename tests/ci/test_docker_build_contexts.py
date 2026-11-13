"""CI builds each Dockerfile from the same build context docker compose uses."""

import re
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root

BUILD_STEP = "Build Dockerfiles"
COMPOSE_FILE = "docker-compose.processing.yml"
# One case arm per line: "./path/Dockerfile.x") context="./ctx" ;;
CASE_ARM = re.compile(r'"(\./[^"]+)"\)\s*context="([^"]+)"')


@pytest.fixture(scope="module")
def root() -> Path:
    found = find_project_root()
    assert found is not None
    return found


def build_step_run(root: Path) -> str:
    workflow: dict[str, Any] = yaml.safe_load(
        (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if step.get("name") == BUILD_STEP:
                return step["run"]
    raise LookupError(f"no '{BUILD_STEP}' step in ci.yml")


def ci_contexts(root: Path) -> dict[str, str]:
    return dict(CASE_ARM.findall(build_step_run(root)))


def as_dot_path(path: PurePosixPath) -> str:
    """Write a repo-relative path the way `find .` prints it: `.` or `./x/y`."""
    return "." if str(path) == "." else f"./{path}"


def compose_contexts(root: Path) -> dict[str, str]:
    compose: dict[str, Any] = yaml.safe_load(
        (root / COMPOSE_FILE).read_text(encoding="utf-8")
    )
    contexts: dict[str, str] = {}
    for service in compose["services"].values():
        build = service.get("build")
        if not isinstance(build, dict):
            continue
        context = PurePosixPath(build["context"])
        dockerfile = context / PurePosixPath(build["dockerfile"])
        contexts[as_dot_path(dockerfile)] = as_dot_path(context)
    return contexts


def test_ci_contexts_match_compose(root: Path) -> None:
    ci = ci_contexts(root)
    compose = compose_contexts(root)
    assert compose, f"no build blocks found in {COMPOSE_FILE}"
    for dockerfile, context in compose.items():
        assert ci.get(dockerfile, ".") == context, dockerfile


def test_ci_context_for_mcp_mock(root: Path) -> None:
    # The mock's compose service is commented out, so compose can't vouch for it.
    assert ci_contexts(root)["./mocks/twin/Dockerfile.mcp"] == "./mocks/twin"


def test_ci_unknown_dockerfile_defaults_to_root(root: Path) -> None:
    assert re.search(r'\*\)\s*context="\."', build_step_run(root))

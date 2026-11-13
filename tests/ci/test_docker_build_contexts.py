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
# The docker build command, from `docker build` to its last argument before `done`.
DOCKER_BUILD = re.compile(r"docker build\b(.*?)\n\s*done", re.DOTALL)
# Folders CI never checks out or that hold no project Dockerfiles.
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__"}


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


def repo_dockerfiles(root: Path) -> list[str]:
    """Every Dockerfile CI's `find` would build, written the way `find .` prints it."""
    found: list[str] = []
    for dirpath, dirnames, filenames in root.walk():
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name.lower().startswith("dockerfile"):
                relative = (dirpath / name).relative_to(root)
                found.append(as_dot_path(PurePosixPath(relative.as_posix())))
    return found


def test_ci_case_arms_name_real_dockerfiles(root: Path) -> None:
    # A typo'd arm matches nothing, so the real file would quietly build from root.
    for dockerfile in ci_contexts(root):
        assert (root / dockerfile).is_file(), dockerfile


def test_every_dockerfile_has_a_known_context(root: Path) -> None:
    # A new Dockerfile must be declared in compose or ci.yml, not left to the default.
    known = ci_contexts(root).keys() | compose_contexts(root).keys()
    dockerfiles = repo_dockerfiles(root)
    assert dockerfiles
    for dockerfile in dockerfiles:
        assert dockerfile in known, dockerfile


def test_ci_docker_build_uses_the_context(root: Path) -> None:
    match = DOCKER_BUILD.search(build_step_run(root))
    assert match is not None
    assert match.group(1).split()[-1] == '"$context"'

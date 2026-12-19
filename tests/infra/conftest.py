"""Fixtures shared by the infra tests."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root


@pytest.fixture(scope="module")
def root() -> Path:
    found = find_project_root()
    assert found is not None
    return found


BASE_COMPOSE_FILES = (
    "compose/services/compose.broker.yml",
    "compose/services/compose.processing.yml",
    "compose/services/compose.monitoring.yml",
    "compose/services/compose.triton-production.yml",
    "compose/services/compose.triton-staging.yml",
    "compose/services/compose.mlops.yml",
    "compose/services/compose.airflow.yml",
)


@pytest.fixture(scope="module")
def compose(root: Path) -> dict[str, Any]:
    root_compose = root / "docker-compose.yml"
    if root_compose.is_file():
        raw = yaml.safe_load(root_compose.read_text(encoding="utf-8"))
        includes = raw.get("include", [])
        if not includes:
            return raw
        rel_paths: list[str] = []
        for inc in includes:
            if isinstance(inc, dict):
                raw_paths = inc.get("path", [])
                rel_paths.extend(
                    [raw_paths] if isinstance(raw_paths, str) else list(raw_paths)
                )
            else:
                rel_paths.append(inc)
    else:
        rel_paths = list(BASE_COMPOSE_FILES)

    merged: dict[str, Any] = {}
    for rel in rel_paths:
        inc_path = root / rel
        if inc_path.exists():
            data = yaml.safe_load(inc_path.read_text(encoding="utf-8")) or {}
            for key, val in data.items():
                if isinstance(val, dict):
                    merged.setdefault(key, {}).update(val)
                elif key not in merged:
                    merged[key] = val
    return merged

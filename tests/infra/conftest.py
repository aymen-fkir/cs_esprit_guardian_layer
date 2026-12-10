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


@pytest.fixture(scope="module")
def compose(root: Path) -> dict[str, Any]:
    raw = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    includes = raw.get("include", [])
    if not includes:
        return raw

    merged: dict[str, Any] = {}
    for inc in includes:
        if isinstance(inc, dict):
            raw_paths = inc.get("path", [])
            paths = [raw_paths] if isinstance(raw_paths, str) else list(raw_paths)
        else:
            paths = [inc]
        for rel in paths:
            inc_path = root / rel
            if inc_path.exists():
                data = yaml.safe_load(inc_path.read_text(encoding="utf-8")) or {}
                for key, val in data.items():
                    if isinstance(val, dict):
                        merged.setdefault(key, {}).update(val)
                    elif key not in merged:
                        merged[key] = val
    return merged

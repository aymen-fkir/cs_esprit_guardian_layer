"""Fixtures for research shared-module tests."""

from __future__ import annotations

import sys
from collections.abc import Iterator

import pytest

from guardian_layer.utils.helpers import find_project_root

# research/ is not an installed package: put the repository root on sys.path
_root = find_project_root()
if _root is not None and str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


@pytest.fixture(autouse=True)
def reset_research_state() -> Iterator[None]:
    """Reset cached research settings after each test."""
    yield
    from research.shared.settings import reset_research_settings

    reset_research_settings()

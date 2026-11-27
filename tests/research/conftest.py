import json
import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from slow_opt_in import skip_slow_unless_selected

from guardian_layer.utils.helpers import find_project_root

# research/ is not an installed package: the repository root makes it importable
_root = find_project_root()
if _root is not None and str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: rebuilds real cached research tables (about an hour); run with -m slow",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    skip_slow_unless_selected(config.option.markexpr, items)


def fixed_data_key(names: tuple[str, ...], settings: object) -> dict[str, Any]:
    """A data_key stand-in: the same for every copy, so the cache-key tests run
    without the Parquet copy and their pinned names do not follow a local export."""
    return {name: "fixed" for name in names}


@pytest.fixture(autouse=True)
def no_parquet_copy_in_keys(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the slow tests rebuild the real cached tables: they key on the real copy
    if request.node.get_closest_marker("slow") is not None:
        return
    from research.shared import long_window, short_window

    monkeypatch.setattr(short_window, "data_key", fixed_data_key)
    monkeypatch.setattr(long_window, "data_key", fixed_data_key)


@pytest.fixture(autouse=True)
def reset_settings_after_test() -> Iterator[None]:
    yield
    from research.shared.settings import reset_research_settings

    reset_research_settings()


def same_ordered(left: object, right: object) -> bool:
    """Equal values AND equal dict key order, tuples counting as lists.

    Dict `==` ignores order, but the order drives result rows and random draws.
    """
    return json.dumps(left) == json.dumps(right)


@pytest.fixture
def assert_same_ordered() -> Callable[[object, object], None]:
    return check_same_ordered


def check_same_ordered(left: object, right: object) -> None:
    assert same_ordered(left, right), f"{json.dumps(left)} != {json.dumps(right)}"

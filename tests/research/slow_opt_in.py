"""Slow research tests run only when asked for with -m (#134)."""

import pytest


def skip_slow_unless_selected(markexpr: str, items: list[pytest.Item]) -> None:
    """Skip the slow tests unless the -m expression names them: a plain pytest run
    must not start an hour-long rebuild."""
    if "slow" in markexpr:
        return
    skip = pytest.mark.skip(reason="slow (about an hour): run with -m slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)

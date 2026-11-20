"""Slow tests run only when -m names them (#134)."""

from typing import Any

import pytest
from slow_opt_in import skip_slow_unless_selected


class FakeItem:
    """Just what skip_slow_unless_selected reads and writes on a pytest.Item."""

    def __init__(self, *keywords: str) -> None:
        self.keywords = dict.fromkeys(keywords, True)
        self.added: list[Any] = []

    def add_marker(self, marker: Any) -> None:
        self.added.append(marker)


def skip_reasons(markexpr: str, item: FakeItem) -> list[str]:
    skip_slow_unless_selected(markexpr, [item])  # pyright: ignore[reportArgumentType]
    return [mark.kwargs["reason"] for mark in item.added]


@pytest.mark.parametrize("markexpr", ["", "not vault"])
def test_slow_skipped_by_default(markexpr: str) -> None:
    reasons = skip_reasons(markexpr, FakeItem("slow"))
    assert reasons == ["slow (about an hour): run with -m slow"]


def test_slow_runs_when_selected() -> None:
    assert skip_reasons("slow", FakeItem("slow")) == []


def test_other_tests_untouched() -> None:
    assert skip_reasons("", FakeItem("fast")) == []

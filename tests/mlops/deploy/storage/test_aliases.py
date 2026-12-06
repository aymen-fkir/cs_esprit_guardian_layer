from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
from gate.fakes import FakeRegistry

from guardian_layer.mlops.deploy.storage.aliases import AliasManager
from guardian_layer.mlops.deploy.utils.schema import AliasSnapshot
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.schema import CandidateRef, LifecycleTags
from guardian_layer.utils.config import (
    ComparisonGateSettings,
    MLflowSettings,
    TritonExportSettings,
)

LOGGER = "guardian_layer.mlops.deploy.storage.aliases"
M = "short_model"
REF = CandidateRef(M, "3")
TAGS = LifecycleTags.from_settings(
    MLflowSettings(), ComparisonGateSettings(), TritonExportSettings()
)


def manager(aliases: dict[str, str]) -> tuple[FakeRegistry, AliasManager]:
    registry = FakeRegistry(aliases={M: dict(aliases)})
    for version in ("1", "2", "3"):
        registry.add_version(M, version, {})
    lifecycle = CandidateLifecycle(registry, TAGS)
    return registry, AliasManager(
        registry, lifecycle, "production", "previous", "candidate"
    )


def test_snapshot_reads_holders() -> None:
    _, aliases = manager({"production": "2", "candidate": "3"})
    assert aliases.snapshot(M, "2") == AliasSnapshot("2", "2", None)


def test_promote_order() -> None:
    registry, aliases = manager({"production": "2", "candidate": "3"})
    aliases.promote(REF, AliasSnapshot("2", "2", "1"))
    assert registry.calls == [
        ("set_alias", M, "previous", "2"),
        ("set_alias", M, "production", "3"),
        ("delete_alias", M, "candidate"),
    ]


def test_promote_first_deploy_skips_previous() -> None:
    registry, aliases = manager({"candidate": "3"})
    aliases.promote(REF, AliasSnapshot(None, None, None))
    assert ("set_alias", M, "previous", "3") not in registry.calls
    assert not [c for c in registry.calls if c[2] == "previous"]
    assert registry.aliases[M] == {"production": "3"}


def test_promote_skips_previous_when_production_already_new() -> None:
    registry, aliases = manager({"production": "3", "previous": "2"})
    aliases.promote(REF, AliasSnapshot("3", "3", "2"))
    assert not [c for c in registry.calls if c[2] == "previous"]
    assert registry.aliases[M] == {"production": "3", "previous": "2"}


def test_restore_puts_holders_back_and_recandidates() -> None:
    registry, aliases = manager({"production": "2", "previous": "1", "candidate": "3"})
    snapshot = AliasSnapshot("2", "2", "1")
    aliases.promote(REF, snapshot)
    aliases.restore(REF, snapshot)
    assert registry.aliases[M] == {"production": "2", "previous": "1", "candidate": "3"}


def test_restore_deletes_alias_without_snapshot_holder() -> None:
    registry, aliases = manager({"candidate": "3"})
    aliases.promote(REF, AliasSnapshot(None, None, None))
    registry.aliases[M]["previous"] = "3"  # a half-finished write
    aliases.restore(REF, AliasSnapshot(None, None, None))
    assert registry.aliases[M] == {"candidate": "3"}


@pytest.fixture
def alias_log(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Iterator[pytest.LogCaptureFixture]:
    # caplog's handler on the module logger only: whether guardian_layer propagates
    # to root depends on which test configured logging first
    module_logger = logging.getLogger(LOGGER)
    monkeypatch.setattr(module_logger, "propagate", False)
    module_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=LOGGER)
    yield caplog
    module_logger.removeHandler(caplog.handler)


def test_promote_and_restore_log_each_alias_move(
    alias_log: pytest.LogCaptureFixture,
) -> None:
    # review I4: every alias write is logged, so a half-finished move can be traced
    _, aliases = manager({"production": "2", "candidate": "3"})
    snapshot = AliasSnapshot("2", "2", None)
    aliases.promote(REF, snapshot)
    aliases.restore(REF, snapshot)
    messages = [record.getMessage() for record in alias_log.records]
    assert messages == [
        f"Alias previous -> {M} v2",
        f"Alias production -> {M} v3",
        f"Alias candidate removed from {M}",
        f"Alias production -> {M} v2",
        f"Alias previous removed from {M}",
        f"Alias candidate -> {M} v3",
    ]

from __future__ import annotations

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

from __future__ import annotations

from pathlib import Path

from deploy.fakes import BrokenVolume, FakeAliases, FakeTriton
from guardian_layer.mlops.deploy.pipeline.rollback import Rollback
from guardian_layer.mlops.deploy.utils.schema import AliasSnapshot, Progress
from guardian_layer.mlops.gate.utils.schema import CandidateRef

REF = CandidateRef("short_window", "3")
SNAPSHOT = AliasSnapshot(served_version=None, production="2", previous="1")


def test_nothing_changed_returns_none(tmp_path: Path) -> None:
    triton = FakeTriton(tmp_path)
    aliases = FakeAliases()
    result = Rollback(BrokenVolume(), triton, aliases).run(
        REF, Progress(snapshot=SNAPSHOT)
    )
    assert result is None
    assert (triton.calls, aliases.restored) == ([], [])


def test_a_failed_step_is_named_and_the_rest_still_run(tmp_path: Path) -> None:
    triton = FakeTriton(tmp_path)
    aliases = FakeAliases()
    progress = Progress(snapshot=SNAPSHOT, volume_touched=True, aliases_started=True)
    failed = Rollback(BrokenVolume(), triton, aliases).run(REF, progress)
    assert failed == ["restore volume"]
    assert ("unload", "short_window") in triton.calls
    assert aliases.restored == [("3", SNAPSHOT)]

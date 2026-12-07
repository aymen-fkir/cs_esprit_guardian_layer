from __future__ import annotations

from pathlib import Path

import pytest
from gate.fakes import FakeRegistry

from deploy.fakes import FakeAlerter, FakeTriton
from guardian_layer.mlops.deploy.exceptions import ReconciliationError
from guardian_layer.mlops.deploy.reconcile import Reconciler
from guardian_layer.mlops.gate.exceptions import NotificationError
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.schema import LifecycleTags
from guardian_layer.mlops.triton.exceptions import TritonUnavailableError
from guardian_layer.mlops.triton.schema import ServedModel
from guardian_layer.utils.config import (
    ComparisonGateSettings,
    MLflowSettings,
    TritonExportSettings,
)

M = "short_window"
L = "long_window_24h"
TAGS = LifecycleTags.from_settings(
    MLflowSettings(), ComparisonGateSettings(), TritonExportSettings()
)


def registry_with(production: dict[str, str]) -> FakeRegistry:
    """Each model's production alias on a registered version."""
    registry = FakeRegistry()
    for name, version in production.items():
        registry.add_version(name, version, {})
        registry.aliases[name] = {"production": version}
    return registry


def test_mismatch_alerts_and_raises(tmp_path: Path) -> None:
    triton = FakeTriton(volume=tmp_path, extra_index=[ServedModel(M, "2", "READY")])
    alerter = FakeAlerter()
    registry = registry_with({M: "3"})
    reconciler = Reconciler(
        triton, CandidateLifecycle(registry, TAGS), alerter, "production"
    )
    with pytest.raises(ReconciliationError, match=M):
        reconciler.check([M])
    ((subject, text),) = alerter.sent
    assert subject == "[guardian-layer] Triton and production disagree: short_window"
    assert "['2']" in text and "v3" in text


def checked(
    tmp_path: Path,
    index: list[ServedModel],
    production: dict[str, str],
    models: list[str],
) -> tuple[FakeAlerter, ReconciliationError | None]:
    """Check `models` against a scripted index: what was emailed, what was raised."""
    alerter = FakeAlerter()
    registry = registry_with(production)
    triton = FakeTriton(volume=tmp_path, extra_index=index)
    reconciler = Reconciler(
        triton, CandidateLifecycle(registry, TAGS), alerter, "production"
    )
    try:
        reconciler.check(models)
    except ReconciliationError as error:
        return alerter, error
    return alerter, None


def test_match_ok(tmp_path: Path) -> None:
    alerter, error = checked(tmp_path, [ServedModel(M, "3", "READY")], {M: "3"}, [M])
    assert error is None
    assert alerter.sent == []


def test_nothing_served_no_alias_ok(tmp_path: Path) -> None:
    alerter, error = checked(tmp_path, [], {}, [M])
    assert error is None
    assert alerter.sent == []


def test_two_ready_versions_alerts(tmp_path: Path) -> None:
    index = [ServedModel(M, "2", "READY"), ServedModel(M, "3", "READY")]
    alerter, error = checked(tmp_path, index, {M: "3"}, [M])
    assert error is not None
    ((_, text),) = alerter.sent
    assert "['2', '3']" in text


def test_served_without_alias_alerts(tmp_path: Path) -> None:
    alerter, error = checked(tmp_path, [ServedModel(M, "3", "READY")], {}, [M])
    assert error is not None
    assert len(alerter.sent) == 1


def test_triton_down_alerts(tmp_path: Path) -> None:
    triton = FakeTriton(volume=tmp_path)
    triton.failures["index"] = [TritonUnavailableError("no answer")]
    alerter = FakeAlerter()
    registry = registry_with({M: "3"})
    reconciler = Reconciler(
        triton, CandidateLifecycle(registry, TAGS), alerter, "production"
    )
    with pytest.raises(ReconciliationError, match="unreachable"):
        reconciler.check([M, L])
    ((subject, text),) = alerter.sent
    assert subject == (
        "[guardian-layer] Triton and production disagree: short_window, long_window_24h"
    )
    assert "no answer" in text


def test_non_ready_entries_ignored(tmp_path: Path) -> None:
    # Review Focus 4: a version being unloaded or loaded is not served
    index = [
        ServedModel(M, "2", "UNLOADING"),
        ServedModel(M, "3", "READY"),
        ServedModel(M, "4", "LOADING"),
    ]
    alerter, error = checked(tmp_path, index, {M: "3"}, [M])
    assert error is None
    assert alerter.sent == []


def test_checks_every_model_before_raising(tmp_path: Path) -> None:
    index = [ServedModel(M, "2", "READY"), ServedModel(L, "5", "READY")]
    alerter, error = checked(tmp_path, index, {M: "3", L: "6"}, [M, L])
    assert error is not None
    assert M in str(error) and L in str(error)
    subjects = [subject for subject, _ in alerter.sent]
    assert subjects == [
        "[guardian-layer] Triton and production disagree: short_window",
        "[guardian-layer] Triton and production disagree: long_window_24h",
    ]


class BrokenAlerter:
    def send_plain(self, subject: str, body: str) -> None:
        raise NotificationError("smtp down")


def test_alert_failure_still_checks_all_models_and_raises_reconciliation_error(
    tmp_path: Path,
) -> None:
    index = [ServedModel(M, "2", "READY"), ServedModel(L, "5", "READY")]
    triton = FakeTriton(volume=tmp_path, extra_index=index)
    registry = registry_with({M: "3", L: "6"})
    reconciler = Reconciler(
        triton, CandidateLifecycle(registry, TAGS), BrokenAlerter(), "production"
    )
    with pytest.raises(ReconciliationError) as caught:
        reconciler.check([M, L])
    assert M in str(caught.value) and L in str(caught.value)


def test_alert_failure_on_triton_down_preserves_reconciliation_error(
    tmp_path: Path,
) -> None:
    triton = FakeTriton(volume=tmp_path)
    triton.failures["index"] = [TritonUnavailableError("no answer")]
    registry = registry_with({M: "3"})
    reconciler = Reconciler(
        triton, CandidateLifecycle(registry, TAGS), BrokenAlerter(), "production"
    )
    with pytest.raises(ReconciliationError, match="unreachable"):
        reconciler.check([M, L])

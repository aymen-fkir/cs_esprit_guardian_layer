from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from mlflow.exceptions import MlflowException

from deploy.fakes import (
    DeployRegistry,
    FakeAlerter,
    FakeBuckets,
    FakeTriton,
    make_export,
)
from guardian_layer.mlops.deploy import deploy as deploy_module
from guardian_layer.mlops.deploy.deploy import (
    ModelDeployer,
    deploy_payload,
    mark_ready_to_deploy,
)
from guardian_layer.mlops.deploy.exceptions import (
    BucketError,
    DeployInputError,
    DeployRefusedError,
    ExportIntegrityError,
    HealthCheckError,
)
from guardian_layer.mlops.deploy.pipeline.export import ExportFetcher
from guardian_layer.mlops.deploy.pipeline.health import HealthChecker
from guardian_layer.mlops.deploy.pipeline.repository import RepositoryVolume
from guardian_layer.mlops.deploy.storage.aliases import AliasManager
from guardian_layer.mlops.deploy.utils.schema import (
    DeployDependencies,
    DeployOutcome,
    DeployResult,
    DeployTarget,
)
from guardian_layer.mlops.gate.exceptions import NotificationError
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.schema import CandidateRef, LifecycleTags
from guardian_layer.mlops.triton.exceptions import TritonLoadError
from guardian_layer.mlops.triton.schema import ServedModel
from guardian_layer.utils.config import (
    ComparisonGateSettings,
    MLflowSettings,
    TritonDeploySettings,
    TritonExportSettings,
)

M = "short_window"
REF = CandidateRef(M, "3")
PROBAS = [[0.9, 0.1], [0.2, 0.8]]
TAGS = LifecycleTags.from_settings(
    MLflowSettings(), ComparisonGateSettings(), TritonExportSettings()
)


@dataclass
class World:
    registry: DeployRegistry
    buckets: FakeBuckets
    triton: FakeTriton
    alerter: FakeAlerter
    volume_root: Path
    target: DeployTarget
    deployer: ModelDeployer

    def model_dir(self) -> Path:
        return self.volume_root / M

    def config(self) -> str:
        return (self.model_dir() / "config.pbtxt").read_text(encoding="utf-8")


def build(tmp_path: Path, served: tuple[str, ...] = ("2",)) -> World:
    """v3 deployable and candidate; `served` folders on the volume, highest served."""
    registry = DeployRegistry()
    registry.add_export(M, "3", make_export(tmp_path, M, "3", PROBAS))
    aliases = {"candidate": "3"}
    volume_root = tmp_path / "volume"
    for version in served:
        if (M, version) not in registry.version_tags:  # keeps v3's export tags
            registry.add_version(M, version, {"approval_status": "deployed"})
        (volume_root / M / version).mkdir(parents=True)
        (volume_root / M / version / "model.ubj").write_bytes(f"v{version}".encode())
        (volume_root / M / "config.pbtxt").write_text(f"v{version} cfg", "utf-8")
        aliases["production"] = version
    registry.aliases[M] = aliases
    triton = FakeTriton(
        volume=volume_root, probas=PROBAS, loaded={M} if served else set()
    )
    buckets, alerter = FakeBuckets(), FakeAlerter()
    lifecycle = CandidateLifecycle(registry, TAGS)
    deps = DeployDependencies(
        lifecycle=lifecycle,
        aliases=AliasManager(
            registry, lifecycle, "production", "previous", "candidate"
        ),
        fetcher=ExportFetcher(registry, TritonExportSettings()),
        buckets=buckets,
        triton=triton,
        volume=RepositoryVolume(volume_root),
        health=HealthChecker(triton, max_batch_size=64),
        alerter=alerter,
        settings=TritonDeploySettings(),
    )
    target = DeployTarget(
        "production", "http://triton:8000", volume_root, "", (M, "long_window_24h")
    )
    return World(
        registry, buckets, triton, alerter, volume_root, target, ModelDeployer(deps)
    )


@pytest.fixture
def world(tmp_path: Path) -> World:
    return build(tmp_path)


def status(world: World) -> str:
    return world.registry.version_tags[(M, "3")]["approval_status"]


def test_happy_path(world: World) -> None:
    result = world.deployer.deploy(REF, world.target)
    assert result == DeployResult(M, "3", "production", "2", DeployOutcome.DEPLOYED)
    assert world.registry.aliases[M] == {"production": "3", "previous": "2"}
    assert status(world) == "deployed"
    assert ("triton-backup", f"{M}/2/config.pbtxt") in world.buckets.objects
    assert ("triton-backup", f"{M}/2/model.ubj") in world.buckets.objects
    assert ("triton-models", f"{M}/3/model.ubj") in world.buckets.objects
    assert (world.model_dir() / "3" / "model.ubj").exists()
    assert (world.model_dir() / "2" / "model.ubj").exists()  # older folders stay
    assert world.config() == f'name: "{M}"\n'
    assert not (world.model_dir() / "config.pbtxt.previous").exists()
    calls = world.triton.calls
    assert calls.index(("load", M)) < calls.index(("ready", M, "3"))
    assert world.alerter.sent == []


def test_status_tag_written_last(world: World) -> None:
    world.deployer.deploy(REF, world.target)
    assert world.registry.calls[-1] == (
        "set_tag",
        M,
        "3",
        "approval_status",
        "deployed",
    )


def test_first_deploy_no_backup_no_previous(tmp_path: Path) -> None:
    world = build(tmp_path, served=())
    result = world.deployer.deploy(REF, world.target)
    assert result.previous_version is None
    assert result.outcome is DeployOutcome.DEPLOYED
    assert world.registry.aliases[M] == {"production": "3"}
    assert not [key for key in world.buckets.objects if key[0] == "triton-backup"]


def test_already_deployed_is_skipped(world: World) -> None:
    world.registry.version_tags[(M, "3")]["approval_status"] = "deployed"
    result = world.deployer.deploy(REF, world.target)
    assert result.outcome is DeployOutcome.SKIPPED
    assert world.buckets.objects == {}
    assert world.triton.calls == []
    assert world.registry.calls == []
    assert world.alerter.sent == []


@pytest.mark.parametrize("refused", ["pending", "rejected", "expired", "approved"])
def test_refused_statuses(world: World, refused: str) -> None:
    world.registry.version_tags[(M, "3")]["approval_status"] = refused
    with pytest.raises(DeployRefusedError, match=f"status is {refused}"):
        world.deployer.deploy(REF, world.target)
    assert len(world.alerter.sent) == 1
    assert world.triton.calls == []
    assert world.buckets.objects == {}
    assert world.registry.calls == []


def test_env_model_mismatch_refused_before_any_call(world: World) -> None:
    staging = DeployTarget(
        "staging", "http://triton-staging:8000", world.volume_root, "staging/", ("s",)
    )
    with pytest.raises(DeployInputError, match="not a staging model"):
        world.deployer.deploy(REF, staging)
    assert world.registry.calls == []
    assert world.triton.calls == []
    assert world.alerter.sent == []


def test_two_ready_versions_refused_before_anything_changes(world: World) -> None:
    world.triton.extra_index = [ServedModel(M, "1", "READY")]
    with pytest.raises(DeployRefusedError, match=r"\['1', '2'\]"):
        world.deployer.deploy(REF, world.target)
    assert world.buckets.objects == {}
    assert ("load", M) not in world.triton.calls


def test_sha_mismatch_fails_before_volume_touched(world: World) -> None:
    world.registry.version_tags[(M, "3")]["triton_export_sha256"] = "0" * 64
    with pytest.raises(ExportIntegrityError):
        world.deployer.deploy(REF, world.target)
    assert sorted(p.name for p in world.model_dir().iterdir()) == ["2", "config.pbtxt"]
    assert world.config() == "v2 cfg"
    assert world.buckets.objects == {}
    assert len(world.alerter.sent) == 1


def test_load_failure_rolls_back(world: World) -> None:
    world.triton.failures["ready"] = [TritonLoadError("v3 never got ready")]
    with pytest.raises(TritonLoadError, match="never got ready"):
        world.deployer.deploy(REF, world.target)
    assert not (world.model_dir() / "3").exists()
    assert world.config() == "v2 cfg"
    assert world.triton.calls.count(("load", M)) == 2
    assert world.triton.calls[-2:] == [("ready", M, "2"), ("index",)]
    assert world.registry.aliases[M] == {"production": "2", "candidate": "3"}
    assert status(world) == "deployable"
    (subject, text), *_ = world.alerter.sent
    assert "rollback: ok" in text


def test_health_mismatch_rolls_back(world: World) -> None:
    world.triton.probas = [[0.5, 0.5], [0.5, 0.5]]
    with pytest.raises(HealthCheckError):
        world.deployer.deploy(REF, world.target)
    assert not (world.model_dir() / "3").exists()
    assert world.config() == "v2 cfg"
    assert world.triton.calls[-2:] == [("ready", M, "2"), ("index",)]
    assert status(world) == "deployable"
    assert len(world.alerter.sent) == 1


def test_alias_failure_restores_aliases_and_triton(world: World) -> None:
    world.registry.failures[("set_alias", "production")] = MlflowException("down")
    with pytest.raises(MlflowException, match="down"):
        world.deployer.deploy(REF, world.target)
    assert world.registry.aliases[M] == {"production": "2", "candidate": "3"}
    assert world.triton.calls[-2:] == [("ready", M, "2"), ("index",)]
    assert not (world.model_dir() / "3").exists()
    assert status(world) == "deployable"


def test_status_failure_restores_aliases(world: World) -> None:
    world.registry.failures[("set_tag", "deployed")] = MlflowException("down")
    with pytest.raises(MlflowException):
        world.deployer.deploy(REF, world.target)
    assert world.registry.aliases[M] == {"production": "2", "candidate": "3"}


def test_rollback_step_failure_keeps_original_error(world: World) -> None:
    world.triton.failures["ready"] = [
        TritonLoadError("first"),
        TritonLoadError("second"),
    ]
    with pytest.raises(TritonLoadError, match="first"):
        world.deployer.deploy(REF, world.target)
    (_, text), *_ = world.alerter.sent
    assert "rollback failed at: reload v2" in text
    assert "first" in text


def test_first_deploy_failure_unloads_and_removes_model_folder(
    tmp_path: Path,
) -> None:
    world = build(tmp_path, served=())
    world.triton.failures["ready"] = [TritonLoadError("boom")]
    with pytest.raises(TritonLoadError):
        world.deployer.deploy(REF, world.target)
    assert ("unload", M) in world.triton.calls
    assert not world.model_dir().exists()
    assert world.registry.aliases[M] == {"candidate": "3"}


def test_rollback_reports_triton_still_serving_the_failed_version(
    tmp_path: Path,
) -> None:
    # review I2: the real unload swallows its errors, so ask Triton what it serves
    world = build(tmp_path, served=())
    world.triton.unload_ignored = True
    world.triton.failures["ready"] = [TritonLoadError("boom")]
    with pytest.raises(TritonLoadError, match="boom"):
        world.deployer.deploy(REF, world.target)
    ((_, text),) = world.alerter.sent
    assert "rollback failed at: verify Triton" in text
    assert "rollback: ok" not in text


def test_rollback_keeps_versions_on_the_volume_when_nothing_was_served(
    tmp_path: Path,
) -> None:
    # review I1: v2 on the volume but not loaded; the rollback must not wipe it
    world = build(tmp_path)
    world.triton.loaded.clear()
    world.triton.probas = [[0.5, 0.5], [0.5, 0.5]]
    with pytest.raises(HealthCheckError):
        world.deployer.deploy(REF, world.target)
    assert (world.model_dir() / "2" / "model.ubj").read_bytes() == b"v2"
    assert world.config() == "v2 cfg"
    assert not (world.model_dir() / "3").exists()
    assert ("unload", M) in world.triton.calls


def test_resume_when_triton_already_serves_version(tmp_path: Path) -> None:
    # Review Focus 3: a deploy killed after the load, status still deployable
    world = build(tmp_path, served=("2", "3"))
    world.registry.aliases[M] = {"production": "2", "candidate": "3"}
    world.registry.version_tags[(M, "3")]["approval_status"] = "deployable"
    result = world.deployer.deploy(REF, world.target)
    assert result == DeployResult(M, "3", "production", "2", DeployOutcome.DEPLOYED)
    assert ("load", M) not in world.triton.calls
    assert world.buckets.objects == {}
    assert ("infer", M, "3") in world.triton.calls
    assert world.registry.aliases[M] == {"production": "3", "previous": "2"}
    assert (world.model_dir() / "3" / "model.ubj").exists()


def killed_after_load(tmp_path: Path) -> World:
    """A deploy killed after the load: Triton serves v3, the aliases still say v2."""
    world = build(tmp_path, served=("2", "3"))
    world.registry.aliases[M] = {"production": "2", "candidate": "3"}
    # what swap_in kept for a rollback
    (world.model_dir() / "config.pbtxt.previous").write_text("v2 cfg", "utf-8")
    return world


def break_fetch(world: World) -> None:
    world.registry.version_tags[(M, "3")]["triton_export_sha256"] = "0" * 64


def break_health(world: World) -> None:
    world.triton.probas = [[0.5, 0.5], [0.5, 0.5]]


def break_aliases(world: World) -> None:
    world.registry.failures[("set_alias", "production")] = MlflowException("down")


@pytest.mark.parametrize(
    ("break_step", "error"),
    [
        (break_fetch, ExportIntegrityError),
        (break_health, HealthCheckError),
        (break_aliases, MlflowException),
    ],
)
def test_failed_resume_rolls_back_to_the_previous_version(
    tmp_path: Path, break_step: Callable[[World], None], error: type[Exception]
) -> None:
    # review: a failed resume must not leave the unchecked v3 serving
    world = killed_after_load(tmp_path)
    break_step(world)
    with pytest.raises(error):
        world.deployer.deploy(REF, world.target)
    assert not (world.model_dir() / "3").exists()
    assert world.config() == "v2 cfg"
    assert world.triton.calls[-2:] == [("ready", M, "2"), ("index",)]
    assert world.registry.aliases[M] == {"production": "2", "candidate": "3"}
    assert status(world) == "deployable"
    ((_, text),) = world.alerter.sent
    assert "resumed: an earlier run loaded v3; rollback: ok" in text


def test_failed_resume_after_the_alias_move_keeps_triton_on_v3(
    tmp_path: Path,
) -> None:
    # the killed run moved production, so v3 had passed its health check
    world = killed_after_load(tmp_path)
    world.registry.aliases[M] = {"production": "3", "previous": "2", "candidate": "3"}
    break_aliases(world)
    with pytest.raises(MlflowException):
        world.deployer.deploy(REF, world.target)
    assert ("load", M) not in world.triton.calls
    assert (world.model_dir() / "3" / "model.ubj").exists()
    assert world.registry.aliases[M] == {
        "production": "3",
        "previous": "2",
        "candidate": "3",
    }


def test_failed_resume_of_a_first_deploy_unloads_and_removes_the_folder(
    tmp_path: Path,
) -> None:
    world = build(tmp_path, served=("3",))
    world.registry.aliases[M] = {"candidate": "3"}
    break_health(world)
    with pytest.raises(HealthCheckError):
        world.deployer.deploy(REF, world.target)
    assert ("unload", M) in world.triton.calls
    assert not world.model_dir().exists()


def test_failed_deploy_rolls_back_past_a_killed_deploys_leftover(
    tmp_path: Path,
) -> None:
    # review: v2's deploy was killed after its swap and never rerun; the v3
    # rollback must bring v1 back, not load the unchecked v2, and the backup of v1
    # must carry v1's config rather than v2's
    world = build(tmp_path, served=("1",))
    world.triton.pinned[M] = "1"
    (world.model_dir() / "2").mkdir()
    (world.model_dir() / "config.pbtxt.previous").write_text("v1 cfg", "utf-8")
    (world.model_dir() / "config.pbtxt").write_text("v2 cfg", "utf-8")
    break_health(world)
    with pytest.raises(HealthCheckError):
        world.deployer.deploy(REF, world.target)
    assert world.buckets.objects[("triton-backup", f"{M}/1/config.pbtxt")] == b"v1 cfg"
    assert not (world.model_dir() / "2").exists()
    assert world.config() == "v1 cfg"
    ((_, text),) = world.alerter.sent
    assert "rollback: ok" in text


def test_failed_first_deploy_cleans_killed_earlier_version_leftover(
    tmp_path: Path,
) -> None:
    # v2's first deploy was killed after swap_in (nothing served or promoted);
    # a failed v3 deploy must clean v2 and remove the model folder on rollback
    world = build(tmp_path, served=())
    (world.model_dir() / "2").mkdir(parents=True)
    (world.model_dir() / "2" / "model.ubj").write_bytes(b"v2")
    (world.model_dir() / "config.pbtxt").write_text("v2 cfg", "utf-8")
    break_health(world)
    with pytest.raises(HealthCheckError):
        world.deployer.deploy(REF, world.target)
    assert ("unload", M) in world.triton.calls
    assert not world.model_dir().exists()


def test_failed_retry_of_a_first_deploy_killed_in_staging_removes_the_folder(
    tmp_path: Path,
) -> None:
    # review: a folder holding only .staging-* is not a model a rollback keeps
    world = build(tmp_path, served=())
    (world.model_dir() / ".staging-ab12cd34").mkdir(parents=True)
    break_health(world)
    with pytest.raises(HealthCheckError):
        world.deployer.deploy(REF, world.target)
    assert ("unload", M) in world.triton.calls
    assert not world.model_dir().exists()


def test_alert_subject_format(world: World) -> None:
    world.triton.failures["ready"] = [TritonLoadError("boom")]
    with pytest.raises(TritonLoadError):
        world.deployer.deploy(REF, world.target)
    (subject, text), *_ = world.alerter.sent
    assert subject == "[guardian-layer] deploy failed: short_window v3 (production)"
    for part in ("short_window", "v3", "production", "load", "boom"):
        assert part in text


def test_alert_failure_never_replaces_original_error(world: World) -> None:
    class BrokenAlerter:
        def send_plain(self, subject: str, body: str) -> None:
            raise NotificationError("smtp down")

    world.deployer.deps = replace(world.deployer.deps, alerter=BrokenAlerter())
    world.triton.failures["ready"] = [TritonLoadError("boom")]
    with pytest.raises(TritonLoadError, match="boom"):
        world.deployer.deploy(REF, world.target)


def test_deploy_payload_is_plain_strings() -> None:
    result = DeployResult(M, "3", "production", None, DeployOutcome.SKIPPED)
    assert deploy_payload(result) == {
        "model_name": M,
        "version": "3",
        "environment": "production",
        "previous_version": None,
        "outcome": "skipped",
    }


@pytest.fixture
def patched_lifecycle(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> World:
    lifecycle = CandidateLifecycle(world.registry, TAGS)
    monkeypatch.setattr(deploy_module, "project_root", lambda: tmp_path)
    monkeypatch.setattr(
        deploy_module, "configure_mlflow_authentication", lambda _: None
    )
    monkeypatch.setattr(deploy_module, "load_lifecycle", lambda: lifecycle)
    return world


@pytest.mark.parametrize("current", ["deployable", "deployed"])
def test_mark_ready_to_deploy_noop_when_deployable_or_deployed(
    patched_lifecycle: World, current: str
) -> None:
    patched_lifecycle.registry.version_tags[(M, "3")]["approval_status"] = current
    mark_ready_to_deploy(M, "3")
    assert patched_lifecycle.registry.calls == []


def test_mark_ready_to_deploy_calls_mark_deployable(patched_lifecycle: World) -> None:
    patched_lifecycle.registry.version_tags[(M, "3")]["approval_status"] = "approved"
    mark_ready_to_deploy(M, "3")
    assert status(patched_lifecycle) == "deployable"


def refuse_sign_in(*args: object) -> None:
    raise BucketError("sign-in refused")


def test_setup_failure_sends_an_alert(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # review I3: a failure before the deployer exists (sign-in, MLflow auth) still
    # emails an alert
    alerter = FakeAlerter()
    monkeypatch.setattr(deploy_module, "project_root", lambda: tmp_path)
    monkeypatch.setattr(
        deploy_module, "configure_mlflow_authentication", lambda _: None
    )
    monkeypatch.setattr(deploy_module, "load_email_notifier", lambda *_: alerter)
    monkeypatch.setattr(deploy_module, "MlflowClient", DeployRegistry)
    monkeypatch.setattr(deploy_module, "SupabaseApiSettings", lambda: None)
    monkeypatch.setattr(deploy_module, "connect_buckets", refuse_sign_in)
    with pytest.raises(BucketError, match="sign-in refused"):
        deploy_module.deploy_model(M, "3", "production")
    ((subject, text),) = alerter.sent
    assert subject == "[guardian-layer] deploy failed: short_window v3 (production)"
    assert "failed step: setup" in text
    assert "sign-in refused" in text
    assert "rollback: not needed, nothing served was changed" in text

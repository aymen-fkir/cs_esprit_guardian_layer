"""RepositoryVolume: stage, swap and roll back a model folder on the shared volume."""

from pathlib import Path

import pytest

from guardian_layer.mlops.deploy.pipeline.repository import RepositoryVolume

MODEL = "short_window"


@pytest.fixture
def volume(tmp_path: Path) -> RepositoryVolume:
    return RepositoryVolume(tmp_path / "repo")


def serve(volume: RepositoryVolume, version: str, config: str = "old") -> Path:
    model = volume.root / MODEL
    (model / version).mkdir(parents=True)
    (model / version / "model.ubj").write_text(f"v{version}", encoding="utf-8")
    (model / "config.pbtxt").write_text(config, encoding="utf-8")
    return model


def staged(volume: RepositoryVolume, config: str = "new") -> Path:
    folder = volume.staging_dir(MODEL)
    (folder / "config.pbtxt").write_text(config, encoding="utf-8")
    (folder / "model.ubj").write_text("v3", encoding="utf-8")
    return folder


def test_staging_dir_is_hidden_and_unique(volume: RepositoryVolume) -> None:
    first, second = volume.staging_dir(MODEL), volume.staging_dir(MODEL)
    assert first != second
    assert first.parent == second.parent == volume.root / MODEL
    assert first.name.startswith(".staging-") and first.is_dir()


def test_swap_in_moves_folder_and_replaces_config(volume: RepositoryVolume) -> None:
    model = serve(volume, "2")
    volume.swap_in(MODEL, "3", staged(volume))
    assert (model / "3" / "model.ubj").read_text(encoding="utf-8") == "v3"
    assert not (model / "3" / "config.pbtxt").exists()
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "new"
    assert (model / "config.pbtxt.previous").read_text(encoding="utf-8") == "old"
    assert not (model / "config.pbtxt.new").exists()
    assert not list(model.glob(".staging-*"))
    assert (model / "2" / "model.ubj").exists()


def test_swap_in_first_deploy_has_no_previous(volume: RepositoryVolume) -> None:
    volume.swap_in(MODEL, "3", staged(volume))
    model = volume.root / MODEL
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "new"
    assert not (model / "config.pbtxt.previous").exists()


def test_swap_in_without_config_fails_before_moving(volume: RepositoryVolume) -> None:
    folder = volume.staging_dir(MODEL)
    (folder / "model.ubj").write_text("v3", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        volume.swap_in(MODEL, "3", folder)
    assert not (volume.root / MODEL / "3").exists()


def test_roll_back_restores_config_and_removes_version(
    volume: RepositoryVolume,
) -> None:
    model = serve(volume, "2")
    volume.swap_in(MODEL, "3", staged(volume))
    volume.staging_dir(MODEL)  # a second leftover
    volume.roll_back(MODEL, "3", first_deploy=False)
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "old"
    assert not (model / "3").exists()
    assert not (model / "config.pbtxt.previous").exists()
    assert not list(model.glob(".staging-*"))
    assert (model / "2" / "model.ubj").exists()


def test_roll_back_before_swap_keeps_served_config(volume: RepositoryVolume) -> None:
    model = serve(volume, "2")
    staged(volume)  # staging failed before swap_in
    volume.roll_back(MODEL, "3", first_deploy=False)
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "old"
    assert not list(model.glob(".staging-*"))


def test_roll_back_first_deploy_removes_model_folder(volume: RepositoryVolume) -> None:
    volume.swap_in(MODEL, "3", staged(volume))
    volume.roll_back(MODEL, "3", first_deploy=True)
    assert not (volume.root / MODEL).exists()


def test_clean_removes_crash_leftovers(volume: RepositoryVolume) -> None:
    # Review Focus 2: a deploy killed mid-swap leaves these behind
    model = serve(volume, "2")
    (model / ".staging-ab12cd34").mkdir()
    (model / "config.pbtxt.new").write_text("half", encoding="utf-8")
    (model / "config.pbtxt.previous").write_text("older", encoding="utf-8")
    (model / "3").mkdir()
    volume.clean(MODEL, served="2", version="3")
    assert sorted(p.name for p in model.iterdir()) == ["2", "config.pbtxt"]
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "old"


def test_clean_keeps_served_target_version(volume: RepositoryVolume) -> None:
    model = serve(volume, "3")
    volume.clean(MODEL, served="3", version="3")
    assert (model / "3" / "model.ubj").exists()


def test_clean_on_missing_model_folder_is_a_no_op(volume: RepositoryVolume) -> None:
    volume.clean(MODEL, served=None, version="3")
    assert not (volume.root / MODEL).exists()


def test_tidy_removes_previous_config(volume: RepositoryVolume) -> None:
    model = serve(volume, "2")
    volume.swap_in(MODEL, "3", staged(volume))
    volume.tidy(MODEL)
    assert not (model / "config.pbtxt.previous").exists()
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "new"


def test_served_files_lists_config_and_version_files(
    volume: RepositoryVolume,
) -> None:
    model = serve(volume, "2")
    assert volume.served_files(MODEL, "2") == [
        model / "config.pbtxt",
        model / "2" / "model.ubj",
    ]


def test_clean_restores_config_a_killed_swap_replaced(volume: RepositoryVolume) -> None:
    # killed after os.replace: config.pbtxt is the unserved v3's, .previous v2's
    model = serve(volume, "2", config="new")
    (model / "config.pbtxt.previous").write_text("old", encoding="utf-8")
    (model / "3").mkdir()
    volume.clean(MODEL, served="2", version="3")
    assert sorted(p.name for p in model.iterdir()) == ["2", "config.pbtxt"]
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "old"


def test_clean_drops_previous_left_by_a_finished_deploy(
    volume: RepositoryVolume,
) -> None:
    model = serve(volume, "3", config="v3")
    (model / "config.pbtxt.previous").write_text("v2", encoding="utf-8")
    volume.clean(MODEL, served="3", version="4")
    assert sorted(p.name for p in model.iterdir()) == ["3", "config.pbtxt"]
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "v3"


def test_clean_removes_a_killed_deploys_version_above_the_served_one(
    volume: RepositoryVolume,
) -> None:
    # review: v3's deploy was killed after its swap and never rerun (v3 lost
    # candidate); Triton loads the highest folder, so a reload must not find v3
    model = serve(volume, "2", config="v3")
    (model / "1").mkdir()  # an older version: stays, as after any deploy
    (model / "3").mkdir()
    (model / "config.pbtxt.previous").write_text("v2", encoding="utf-8")
    volume.clean(MODEL, served="2", version="4")
    assert sorted(p.name for p in model.iterdir()) == ["1", "2", "config.pbtxt"]
    assert (model / "config.pbtxt").read_text(encoding="utf-8") == "v2"


def test_kept_version_is_the_highest_other_version(volume: RepositoryVolume) -> None:
    model = serve(volume, "2")
    for name in ("10", "11", ".staging-ab12cd34"):
        (model / name).mkdir()
    assert volume.kept_version(MODEL, "11") == "10"  # numbers, not text order


def test_kept_version_none_when_only_the_new_version_is_there(
    volume: RepositoryVolume,
) -> None:
    # review: what a killed first deploy leaves is not a model a rollback keeps
    assert volume.kept_version(MODEL, "3") is None  # no folder yet
    staged(volume)  # killed while staging
    assert volume.kept_version(MODEL, "3") is None
    serve(volume, "3")  # killed after the swap
    assert volume.kept_version(MODEL, "3") is None


def test_clean_when_nothing_served_removes_all_leftovers_and_config(
    volume: RepositoryVolume,
) -> None:
    model = serve(volume, "2", config="v2")
    (model / "config.pbtxt.new").write_text("half", encoding="utf-8")
    volume.clean(MODEL, served=None, version="3")
    assert list(model.iterdir()) == []

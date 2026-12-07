"""The model folder on the volume Triton reads, changed without a half-written state.

A new version is staged in a hidden folder and renamed into place (atomic on one
filesystem); the config is swapped with os.replace. The old config is kept as
config.pbtxt.previous until the deploy succeeds, so a rollback can put it back.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from uuid import uuid4

from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

CONFIG = "config.pbtxt"
NEW_CONFIG = "config.pbtxt.new"
PREVIOUS_CONFIG = "config.pbtxt.previous"
STAGING_PREFIX = ".staging-"


class RepositoryVolume:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _model(self, model: str) -> Path:
        return self.root / model

    def _remove_staging(self, model: str) -> None:
        for leftover in self._model(model).glob(f"{STAGING_PREFIX}*"):
            shutil.rmtree(leftover)

    def kept_version(self, model: str, version: str) -> str | None:
        """The highest version folder other than `version`: what a rollback keeps.

        None when there is none, as after a killed first deploy."""
        folder = self._model(model)
        if not folder.is_dir():
            return None
        others = [
            p.name
            for p in folder.iterdir()
            if p.is_dir() and p.name.isdigit() and p.name != version
        ]
        return max(others, key=int) if others else None

    def served_files(self, model: str, version: str) -> list[Path]:
        """The served config and version files, for the backup."""
        folder = self._model(model)
        files = sorted(p for p in (folder / version).iterdir() if p.is_file())
        return [folder / CONFIG, *files]

    def clean(self, model: str, served: str | None, version: str) -> None:
        """Remove what a killed deploy may have left; never the served version.

        Leftovers: `version`, any version above the served one (a killed deploy of a
        version that lost candidate), or every version when nothing is served/promoted,
        because Triton loads the highest folder."""
        folder = self._model(model)
        if not folder.is_dir():
            return
        self._remove_staging(model)
        leftovers = [
            p
            for p in folder.iterdir()
            if p.is_dir()
            and p.name.isdigit()
            and p.name != served
            and (served is None or p.name == version or int(p.name) > int(served))
        ]
        # no .new but a .previous: the killed swap_in already put the new config in
        swapped = not (folder / NEW_CONFIG).exists()
        previous = folder / PREVIOUS_CONFIG
        if served is None:
            (folder / CONFIG).unlink(missing_ok=True)
        elif leftovers and swapped and previous.is_file():
            os.replace(previous, folder / CONFIG)
        for name in (NEW_CONFIG, PREVIOUS_CONFIG):
            (folder / name).unlink(missing_ok=True)
        for leftover in leftovers:
            logger.info(
                "Removing unserved %s/%s left on the volume", model, leftover.name
            )
            shutil.rmtree(leftover)

    def staging_dir(self, model: str) -> Path:
        folder = self._model(model) / f"{STAGING_PREFIX}{uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        return folder

    def swap_in(self, model: str, version: str, staged: Path) -> None:
        """Make `staged` (config + model files) the served `version`."""
        folder = self._model(model)
        (staged / CONFIG).replace(folder / NEW_CONFIG)
        staged.rename(folder / version)
        if (folder / CONFIG).is_file():
            shutil.copy2(folder / CONFIG, folder / PREVIOUS_CONFIG)
        os.replace(folder / NEW_CONFIG, folder / CONFIG)

    def roll_back(self, model: str, version: str, first_deploy: bool) -> None:
        """Undo `swap_in` (or a staging that never got that far).

        `first_deploy`: the model folder did not exist before this deploy."""
        folder = self._model(model)
        if first_deploy:
            if folder.exists():
                shutil.rmtree(folder)
            return
        self._remove_staging(model)
        if (folder / version).exists():
            shutil.rmtree(folder / version)
        (folder / NEW_CONFIG).unlink(missing_ok=True)
        if (folder / PREVIOUS_CONFIG).is_file():
            os.replace(folder / PREVIOUS_CONFIG, folder / CONFIG)

    def tidy(self, model: str) -> None:
        (self._model(model) / PREVIOUS_CONFIG).unlink(missing_ok=True)

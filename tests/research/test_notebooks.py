import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from guardian_layer.utils.helpers import find_project_root

NOTEBOOKS = (
    "datasets/datasets",
    "decoupling/decoupling",
    "general_model/general_model",
    "general_model/baseline_training",
    "evaluation/evaluation",
    "optimization/optimization",
    "short_window/short_window",
    "long_window/long_window",
    "cleaning/cleaning",
    "cleaning/recheck",
)
FROZEN = (
    "Reference model, frozen at #129. "
    "Do not run unless a feature change breaks loading or scoring it."
)


def research_dir() -> Path:
    root = find_project_root(Path(__file__))
    assert root is not None
    return root / "research"


def load(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def test_expected_notebooks_exist() -> None:
    for name in NOTEBOOKS:
        assert (research_dir() / f"{name}.ipynb").is_file(), name


def test_no_definitions_in_notebooks() -> None:
    for path in research_dir().glob("**/*.ipynb"):
        if path.name == "research.ipynb":  # the old notebook, deleted in Task 10
            continue
        for cell in load(path):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                assert not re.search(r"^(def|class) ", source, re.M), path


def test_frozen_header() -> None:
    cells = load(research_dir() / "general_model" / "baseline_training.ipynb")
    assert FROZEN in "".join(cells[0]["source"])


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_setup_cell_imports_from_topic_folder(name: str) -> None:
    folder = research_dir() / Path(name).parent
    setup = "".join(load(research_dir() / f"{name}.ipynb")[1]["source"])
    done = subprocess.run(
        ["uv", "run", "python", "-c", setup],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr

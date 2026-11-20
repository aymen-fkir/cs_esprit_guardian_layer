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
    cells = load(research_dir() / f"{name}.ipynb")
    setup = "".join(cells[1]["source"]) + "\n" + "".join(cells[2]["source"])
    done = subprocess.run(
        ["uv", "run", "python", "-c", setup],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def executed_notebooks() -> list[Path]:
    # The frozen reference notebook is never executed, so it has no outputs.
    return [
        research_dir() / f"{name}.ipynb"
        for name in NOTEBOOKS
        if not name.endswith("baseline_training")
    ]


def test_notebooks_have_outputs() -> None:
    for path in executed_notebooks():
        shown = [
            output
            for cell in load(path)
            if cell["cell_type"] == "code"
            for output in cell.get("outputs", [])
            if output["output_type"] in ("display_data", "execute_result")
        ]
        assert shown, path


def test_notebook_size() -> None:
    for path in research_dir().glob("**/*.ipynb"):
        assert path.stat().st_size < 2 * 1024 * 1024, path

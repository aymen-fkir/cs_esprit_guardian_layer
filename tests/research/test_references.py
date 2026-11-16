"""No tracked file points at the deleted research/research.ipynb."""

import subprocess
from pathlib import Path

from research.shared.paths import research_root

OLD_NOTEBOOK = "research/research" + ".ipynb"
SKIPPED_DIRS = ("docs/superpowers/", ".superpowers/")


def test_no_reference_to_old_notebook() -> None:
    root = research_root()
    listing = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    offenders = []
    for name in listing:
        path = Path(root, name)
        if name.startswith(SKIPPED_DIRS) or not path.is_file():
            continue
        if OLD_NOTEBOOK in path.read_text(encoding="utf-8", errors="ignore"):
            offenders.append(name)
    assert not offenders, offenders

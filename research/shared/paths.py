"""Where the research code keeps its files."""

import os
from pathlib import Path

from guardian_layer.utils.helpers import find_project_root


def research_root() -> Path:
    """The repository root; the research code needs the checkout (config, datasets)."""
    root = find_project_root()
    if root is None:
        raise FileNotFoundError("the research code needs the repository checkout")
    return root


def cache_root() -> Path:
    """``$GUARDIAN_DATA_DIR``, else ``~/.cache/guardian_layer``."""
    default = Path.home() / ".cache" / "guardian_layer"
    return Path(os.environ.get("GUARDIAN_DATA_DIR", default))


def resolve_model_dir(configured: str) -> Path:
    """Resolve a configured model directory, expanding ``~`` before joining."""
    return research_root() / Path(configured).expanduser()


def display_model_dir(path: Path) -> str:
    """Format a model directory as repo-relative POSIX when inside the checkout."""
    root = research_root()
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    return path.as_posix()

"""Where the research code keeps its files (#134)."""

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

"""Small helpers of the Triton deploy (#145)."""

from pathlib import Path

from guardian_layer.mlops.triton.schema import ServedModel
from guardian_layer.utils.helpers import find_project_root


def ready_versions(index: list[ServedModel], model_name: str) -> list[str]:
    """The versions of `model_name` Triton serves now; loading or unloading ones are
    not served."""
    found = [m.version for m in index if m.name == model_name and m.state == "READY"]
    return sorted(found, key=int)


def project_root() -> Path:
    """Where secrets/ and config/ are: the tasks run with working_dir=/app."""
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("no project root above the current directory")
    return root

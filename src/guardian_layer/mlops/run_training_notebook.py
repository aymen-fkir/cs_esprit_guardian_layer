"""Execute a model-specific Python training module in an isolated container."""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from guardian_layer.mlops.training_tracking import configure_mlflow_authentication
from guardian_layer.utils.helpers import find_project_root

TRAINING_MODULES = {
    "short": "short_window_training.py",
    "long": "long_window_training.py",
}
NOTEBOOKS = {
    "short": "short_window_training.ipynb",
    "long": "long_window_training.ipynb",
}


def execute_training_notebook(horizon: str) -> None:
    if horizon not in TRAINING_MODULES:
        raise ValueError(f"Unsupported training horizon: {horizon!r}")

    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("Could not locate the Guardian project root.")
    configure_mlflow_authentication(root)
    module_path = (
        root / "infrastructure" / "airflow" / "training" / TRAINING_MODULES[horizon]
    )
    if module_path.is_file():
        runpy.run_path(str(module_path), run_name="__main__")
        return

    # Compatibility for repository checkouts that still contain the notebook.
    notebook_path = root / "training" / NOTEBOOKS[horizon]
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Training module does not exist: {module_path}")

    notebook = nbformat.read(notebook_path, as_version=4)
    executed_notebook = NotebookClient(
        notebook,
        timeout=3600,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    _print_notebook_streams(executed_notebook)


def _print_notebook_streams(notebook: nbformat.NotebookNode) -> None:
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.outputs:
            if output.output_type == "stream":
                print(output.text, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", choices=NOTEBOOKS, required=True)
    args = parser.parse_args()
    execute_training_notebook(args.horizon)


if __name__ == "__main__":
    main()

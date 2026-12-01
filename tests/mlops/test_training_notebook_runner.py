from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from guardian_layer.mlops import run_training_notebook


def test_runner_executes_horizon_notebook_from_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    notebook_path = tmp_path / "training" / "short_window_training.ipynb"
    notebook_path.parent.mkdir()
    notebook_path.touch()
    notebook = SimpleNamespace(
        cells=[
            SimpleNamespace(
                cell_type="code",
                outputs=[
                    SimpleNamespace(output_type="stream", text="training complete\n")
                ],
            )
        ]
    )
    reads: list[Path] = []
    executes: list[tuple[str, str, int]] = []

    monkeypatch.setattr(run_training_notebook, "find_project_root", lambda _: tmp_path)
    monkeypatch.setattr(
        run_training_notebook, "configure_mlflow_authentication", lambda _: None
    )
    monkeypatch.setattr(
        run_training_notebook.nbformat,
        "read",
        lambda path, as_version: reads.append(Path(path)) or notebook,
    )

    class FakeNotebookClient:
        def __init__(self, value, *, timeout, kernel_name, resources):
            executes.append((kernel_name, resources["metadata"]["path"], timeout))

        def execute(self):
            return notebook

    monkeypatch.setattr(run_training_notebook, "NotebookClient", FakeNotebookClient)

    run_training_notebook.execute_training_notebook("short")

    assert reads == [notebook_path]
    assert executes == [("python3", str(tmp_path), 3600)]
    assert capsys.readouterr().out == "training complete\n"


def test_runner_rejects_unknown_horizon() -> None:
    with pytest.raises(ValueError, match="Unsupported training horizon"):
        run_training_notebook.execute_training_notebook("medium")

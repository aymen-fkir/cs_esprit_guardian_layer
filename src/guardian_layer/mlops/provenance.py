"""Training-run provenance."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def git_commit(root: Path) -> str:
    commit = os.environ.get("GIT_COMMIT", "").strip()
    if commit:
        return commit
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if not commit:
        raise RuntimeError("Could not determine the source Git commit.")
    return commit


def airflow_context() -> tuple[str, str]:
    return (
        os.environ.get("AIRFLOW_CTX_DAG_ID", "manual"),
        os.environ.get("AIRFLOW_CTX_DAG_RUN_ID", "manual"),
    )

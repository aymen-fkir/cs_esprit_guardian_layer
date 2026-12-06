"""Comparison artifacts logged on the candidate's run (#142)."""

from __future__ import annotations

import uuid

from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.pipeline.report import render_table
from guardian_layer.mlops.gate.utils.schema import ComparisonResult

COMPARISON_DIR = "comparison"
JSON_FILE = "comparison.json"
MARKDOWN_FILE = "comparison.md"


def attempt_folder() -> str:
    """A new folder per gate attempt: the artifact store (Supabase) is append-only,
    so a rerun after a crash could not rewrite the first attempt's files."""
    return f"{COMPARISON_DIR}/{uuid.uuid4().hex[:8]}"


def log_comparison(
    client: RegistryClient, run_id: str, result: ComparisonResult, folder: str
) -> None:
    client.log_dict(run_id, result.to_dict(), f"{folder}/{JSON_FILE}")
    client.log_text(run_id, render_table(result), f"{folder}/{MARKDOWN_FILE}")

"""Shared secret-file loading."""

from __future__ import annotations

from pathlib import Path


def read_secret_file(root: Path, filename: str) -> str:
    path = root / "secrets" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required secret file is missing: {path}")
    value = path.read_text(encoding="utf-8-sig").strip()
    if not value:
        raise ValueError(f"Required secret file is empty: {path}")
    return value

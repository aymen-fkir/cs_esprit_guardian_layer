"""Shared pytest hooks for parallel test execution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _cap_blas_threads() -> None:
    """Prevent OpenMP/BLAS/XGBoost thread oversubscription across xdist workers."""
    for var in _THREAD_ENV_VARS:
        os.environ.setdefault(var, "1")


if "PYTEST_XDIST_WORKER" in os.environ:
    _cap_blas_threads()


def pytest_configure(config: Any) -> None:
    """Propagate single-threaded BLAS/OMP caps to spawned xdist workers."""
    numprocesses = getattr(config.option, "numprocesses", None)
    if numprocesses not in (None, 0, "0"):
        _cap_blas_threads()


@pytest.fixture(scope="session", autouse=True)
def _ensure_verdict_signing_key_for_tests(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Provide an ephemeral Ed25519 key in CI where git-ignored secrets/ is absent."""
    if os.environ.get("VERDICT_SIGNING_KEY_FILE"):
        return
    repo_secret = (
        Path(__file__).resolve().parents[1] / "secrets" / "verdict_signing_key.pem"
    )
    if repo_secret.is_file() and repo_secret.stat().st_size > 0:
        return
    key_path = tmp_path_factory.mktemp("verdict_keys") / "verdict_signing_key.pem"
    pem = Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    key_path.write_bytes(pem)
    os.environ["VERDICT_SIGNING_KEY_FILE"] = str(key_path)

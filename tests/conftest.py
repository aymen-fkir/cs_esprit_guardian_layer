"""Shared pytest hooks for parallel test execution."""

from __future__ import annotations

import os
from typing import Any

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

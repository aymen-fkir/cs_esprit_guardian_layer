"""Worker and chunk counts for the research notebooks' process pools (#134)."""

import os

import psutil

from research.shared.settings import get_research_settings


def worker_count(
    cores: int, available_gb: float, memory_per_worker_gb: float, override: int | None
) -> int:
    """Workers the machine can feed: bounded by cores and by free RAM, never below 1."""
    wanted = override or int(available_gb // memory_per_worker_gb)
    return max(1, min(cores, wanted))


def machine_workers() -> int:
    """worker_count for this machine and the configured settings."""
    settings = get_research_settings().parallel
    return worker_count(
        os.cpu_count() or 1,
        psutil.virtual_memory().available / 1024**3,
        settings.memory_per_worker_gb,
        settings.workers,
    )


def chunk_count(windows: int, workers: int, chunks_per_worker: int) -> int:
    """Chunks to cut the windows into: a few per worker, never more than windows."""
    return max(1, min(windows, workers * chunks_per_worker))

"""Worker and chunk counts are sized from the machine (#134)."""

from research.shared.parallel import chunk_count, machine_workers, worker_count


def test_worker_count_bounds() -> None:
    assert worker_count(16, 23.7, 1.0, None) == 16
    assert worker_count(16, 3.0, 1.0, None) == 3
    assert worker_count(2, 0.2, 1.0, None) == 1
    assert worker_count(4, 100.0, 1.0, 9) == 4
    assert worker_count(16, 23.7, 1.0, 5) == 5


def test_chunk_count() -> None:
    assert chunk_count(0, 8, 4) == 1
    assert chunk_count(3, 8, 4) == 3
    assert chunk_count(10_000, 8, 4) == 32


def test_machine_workers_is_at_least_one() -> None:
    assert machine_workers() >= 1

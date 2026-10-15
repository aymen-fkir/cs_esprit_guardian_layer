from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from guardian_layer.storage.connections.postgress import Postgress
from guardian_layer.utils.connection import (
    DatabaseConnection,
    lifespan,
)

CONNECTION_STRING = "postgresql://localhost:5432/test_db"


@pytest.fixture
def database():
    """Provide an isolated Singleton for each test."""
    DatabaseConnection._instance = None

    db = DatabaseConnection()

    yield db

    if db._pool is not None:
        db.shutdown()

    DatabaseConnection._instance = None


@pytest.fixture
def mock_pool():
    """Mock PostgreSQL ConnectionPool."""
    with patch("guardian_layer.utils.connection.ConnectionPool") as pool_class:
        pool = MagicMock()
        pool_class.return_value = pool

        yield pool_class, pool


def test_singleton_returns_same_instance(database):
    """Verify all instances reference the same manager."""
    db1 = DatabaseConnection()
    db2 = DatabaseConnection()

    assert db1 is db2
    assert db1 is database


def test_startup_creates_connection_pool(database, mock_pool):
    """Verify startup creates and opens one pool."""
    pool_class, pool = mock_pool

    database.startup(CONNECTION_STRING)

    pool_class.assert_called_once_with(
        conninfo=CONNECTION_STRING,
        min_size=1,
        max_size=10,
        open=False,
    )

    pool.open.assert_called_once_with(wait=True)
    assert database.pool is pool


def test_startup_only_once(database, mock_pool):
    """Reject a second initialization."""
    pool_class, pool = mock_pool

    database.startup(CONNECTION_STRING)

    with pytest.raises(
        RuntimeError,
        match="already initialized",
    ):
        database.startup(CONNECTION_STRING)

    pool_class.assert_called_once()
    pool.open.assert_called_once()


def test_pool_before_startup(database):
    """Reject pool access before initialization."""
    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = database.pool


def test_startup_failure(database, mock_pool):
    """Verify failed startup closes the temporary pool."""
    _, pool = mock_pool
    pool.open.side_effect = RuntimeError("Connection failed")

    with pytest.raises(
        RuntimeError,
        match="Connection failed",
    ):
        database.startup(CONNECTION_STRING)

    pool.close.assert_called_once()
    assert database._pool is None


def test_shutdown_closes_pool(database, mock_pool):
    """Verify shutdown closes the shared pool."""
    _, pool = mock_pool

    database.startup(CONNECTION_STRING)
    database.shutdown()

    pool.close.assert_called_once()
    assert database._pool is None


def test_shutdown_without_startup(database, mock_pool):
    """Verify shutdown is safe without an active pool."""
    pool_class, _ = mock_pool

    database.shutdown()

    pool_class.assert_not_called()


def test_shutdown_failure(database, mock_pool):
    """Verify shutdown errors propagate."""
    _, pool = mock_pool
    pool.close.side_effect = RuntimeError("Close failed")

    database.startup(CONNECTION_STRING)

    with pytest.raises(
        RuntimeError,
        match="Close failed",
    ):
        database.shutdown()

    assert database._pool is pool

    # Allow fixture cleanup without another close failure.
    pool.close.side_effect = None


def test_shared_pool_across_storage_instances(
    database,
    mock_pool,
):
    """Verify multiple Postgress objects reuse one pool."""
    pool_class, pool = mock_pool

    database.startup(CONNECTION_STRING)

    storage1 = Postgress()
    storage2 = Postgress()

    assert storage1.pool is pool
    assert storage2.pool is pool
    assert storage1.pool is storage2.pool

    pool_class.assert_called_once()


def test_lifespan_startup_and_shutdown(database, mock_pool):
    """Verify lifespan manages pool initialization and cleanup."""
    _, pool = mock_pool

    with contextmanager(lifespan)(CONNECTION_STRING):
        assert database.pool is pool
        pool.open.assert_called_once_with(wait=True)
        pool.close.assert_not_called()

    pool.close.assert_called_once()
    assert database._pool is None


def test_lifespan_shutdown_on_exception(database, mock_pool):
    """Verify lifespan closes the pool after application errors."""
    _, pool = mock_pool

    with pytest.raises(RuntimeError, match="Application failed"):
        with contextmanager(lifespan)(CONNECTION_STRING):
            raise RuntimeError("Application failed")

    pool.close.assert_called_once()
    assert database._pool is None


def test_reinitialize_after_shutdown(database, mock_pool):
    """Verify the pool can be reopened after shutdown."""
    pool_class, first_pool = mock_pool

    database.startup(CONNECTION_STRING)
    database.shutdown()

    second_pool = MagicMock()
    pool_class.return_value = second_pool

    database.startup(CONNECTION_STRING)

    assert database.pool is second_pool
    assert database.pool is not first_pool
    assert pool_class.call_count == 2


def test_startup_logging(database, mock_pool):
    """Verify successful initialization is logged."""
    with patch("guardian_layer.utils.connection.logger") as mock_logger:
        database.startup(CONNECTION_STRING)

        mock_logger.info.assert_any_call("PostgreSQL connection pool initialized")


def test_startup_error_logging(database, mock_pool):
    """Verify connection errors are logged."""
    _, pool = mock_pool
    pool.open.side_effect = RuntimeError("Connection failed")

    with patch("guardian_layer.utils.connection.logger") as mock_logger:
        with pytest.raises(RuntimeError):
            database.startup(CONNECTION_STRING)

        mock_logger.exception.assert_called_once_with(
            "Failed to initialize PostgreSQL connection pool"
        )


def test_shutdown_logging(database, mock_pool):
    """Verify successful shutdown is logged."""
    database.startup(CONNECTION_STRING)

    with patch("guardian_layer.utils.connection.logger") as mock_logger:
        database.shutdown()

        mock_logger.info.assert_any_call("PostgreSQL connection pool closed")

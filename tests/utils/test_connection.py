from unittest.mock import MagicMock, patch

import pytest

from guardian_layer.utils.connection import (
    DatabaseConnection,
    lifespan,
)

CONNECTION_STRING = "postgresql://localhost:5432/test_db"


@pytest.fixture(autouse=True)
def reset_singleton():
    """Isolate Singleton state between tests."""
    DatabaseConnection._reset_for_tests()

    yield

    DatabaseConnection._reset_for_tests()


@pytest.fixture
def database():
    """Create the shared database manager."""
    return DatabaseConnection()


@pytest.fixture
def mock_pool():
    """Mock the PostgreSQL connection pool."""
    with patch("guardian_layer.utils.connection.ConnectionPool") as pool_class:
        pool = pool_class.return_value
        yield pool_class, pool


def test_singleton_same_instance(database):
    """All constructors must return the same instance."""
    second = DatabaseConnection()

    assert database is second


def test_singleton_reset(database):
    """Resetting the Singleton creates a new instance."""
    first = database

    DatabaseConnection._reset_for_tests()

    second = DatabaseConnection()

    assert first is not second


def test_singleton_state_shared(database, mock_pool):
    """All references must access the same pool."""
    _, pool = mock_pool

    database.startup(CONNECTION_STRING)

    second = DatabaseConnection()

    assert second.pool is pool
    assert database.pool is second.pool


def test_startup_creates_pool(database, mock_pool):
    """Startup creates and opens the pool."""
    pool_class, pool = mock_pool

    database.startup(CONNECTION_STRING)

    pool_class.assert_called_once_with(
        conninfo=CONNECTION_STRING,
        min_size=1,
        max_size=10,
        timeout=10.0,
        check=pool_class.check_connection,
        name="guardian-layer-pool",
        open=False,
    )

    pool.open.assert_called_once_with(wait=True)
    assert database.pool is pool


def test_startup_custom_configuration(database, mock_pool):
    """Startup accepts custom pool settings."""
    pool_class, pool = mock_pool

    database.startup(
        CONNECTION_STRING,
        min_size=2,
        max_size=20,
        timeout=5.0,
    )

    kwargs = pool_class.call_args.kwargs

    assert kwargs["min_size"] == 2
    assert kwargs["max_size"] == 20
    assert kwargs["timeout"] == 5.0
    assert kwargs["name"] == "guardian-layer-pool"

    pool.open.assert_called_once_with(wait=True)


def test_startup_twice_raises(database, mock_pool):
    """Starting an initialized pool must fail."""
    pool_class, _ = mock_pool

    database.startup(CONNECTION_STRING)

    with pytest.raises(
        RuntimeError,
        match="already initialized",
    ):
        database.startup(CONNECTION_STRING)

    pool_class.assert_called_once()


def test_pool_before_startup_raises(database):
    """Accessing an uninitialized pool must fail."""
    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = database.pool


def test_startup_failure_closes_pool(database, mock_pool):
    """Failed startup must release the temporary pool."""
    _, pool = mock_pool

    pool.open.side_effect = RuntimeError("Connection failed")

    with pytest.raises(
        RuntimeError,
        match="Failed to initialize",
    ) as exc_info:
        database.startup(CONNECTION_STRING)

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    pool.close.assert_called_once()

    with pytest.raises(RuntimeError, match="not initialized"):
        _ = database.pool


def test_startup_cleanup_failure(database, mock_pool):
    """Cleanup failure must not hide the startup error."""
    _, pool = mock_pool

    pool.open.side_effect = RuntimeError("Open failed")
    pool.close.side_effect = RuntimeError("Close failed")

    with patch("guardian_layer.utils.connection.logger") as mock_logger:
        with pytest.raises(
            RuntimeError,
            match="Failed to initialize",
        ) as exc_info:
            database.startup(CONNECTION_STRING)

    assert str(exc_info.value.__cause__) == "Open failed"
    mock_logger.exception.assert_called_once_with("Failed to clean up connection pool")


def test_shutdown_closes_pool(database, mock_pool):
    """Shutdown closes and clears the pool."""
    _, pool = mock_pool

    database.startup(CONNECTION_STRING)
    database.shutdown()

    pool.close.assert_called_once()

    with pytest.raises(RuntimeError, match="not initialized"):
        _ = database.pool


def test_shutdown_without_startup(database, mock_pool):
    """Shutdown without startup is safe."""
    pool_class, _ = mock_pool

    database.shutdown()

    pool_class.assert_not_called()


def test_shutdown_twice(database, mock_pool):
    """Repeated shutdown does not close the pool twice."""
    _, pool = mock_pool

    database.startup(CONNECTION_STRING)

    database.shutdown()
    database.shutdown()

    pool.close.assert_called_once()


def test_shutdown_failure_clears_reference(database, mock_pool):
    """A failed close must still clear the pool reference."""
    _, pool = mock_pool

    database.startup(CONNECTION_STRING)
    pool.close.side_effect = RuntimeError("Close failed")

    with pytest.raises(RuntimeError, match="Close failed"):
        database.shutdown()

    assert database._pool is None


def test_restart_after_shutdown(database, mock_pool):
    """The pool can be initialized again after shutdown."""
    pool_class, first_pool = mock_pool

    database.startup(CONNECTION_STRING)
    database.shutdown()

    second_pool = MagicMock()
    pool_class.return_value = second_pool

    database.startup(CONNECTION_STRING)

    assert database.pool is second_pool
    assert database.pool is not first_pool
    assert pool_class.call_count == 2


def test_reset_closes_pool(database, mock_pool):
    """Resetting the Singleton closes the active pool."""
    _, pool = mock_pool

    database.startup(CONNECTION_STRING)
    DatabaseConnection._reset_for_tests()

    pool.close.assert_called_once()
    assert DatabaseConnection._instance is None


def test_reset_on_shutdown_failure(database, mock_pool):
    """Reset clears Singleton identity even if close fails."""
    _, pool = mock_pool

    database.startup(CONNECTION_STRING)
    pool.close.side_effect = RuntimeError("Close failed")

    with pytest.raises(RuntimeError, match="Close failed"):
        DatabaseConnection._reset_for_tests()

    assert DatabaseConnection._instance is None


def test_lifespan_startup_shutdown(database, mock_pool):
    """Lifespan opens and closes the pool."""
    _, pool = mock_pool

    with lifespan(CONNECTION_STRING):
        assert database.pool is pool
        pool.open.assert_called_once_with(wait=True)
        pool.close.assert_not_called()

    pool.close.assert_called_once()
    assert database._pool is None


def test_lifespan_custom_configuration(database, mock_pool):
    """Lifespan forwards pool configuration."""
    pool_class, _ = mock_pool

    with lifespan(
        CONNECTION_STRING,
        min_size=3,
        max_size=15,
        timeout=7.0,
    ):
        kwargs = pool_class.call_args.kwargs

        assert kwargs["min_size"] == 3
        assert kwargs["max_size"] == 15
        assert kwargs["timeout"] == 7.0


def test_lifespan_cleanup_on_exception(database, mock_pool):
    """Lifespan cleans up when application code fails."""
    _, pool = mock_pool

    with pytest.raises(
        RuntimeError,
        match="Application error",
    ):
        with lifespan(CONNECTION_STRING):
            raise RuntimeError("Application error")

    pool.close.assert_called_once()
    assert database._pool is None


def test_lifespan_startup_failure(database, mock_pool):
    """Failed lifespan startup must not expose a pool."""
    _, pool = mock_pool

    pool.open.side_effect = RuntimeError("Connection failed")

    with pytest.raises(
        RuntimeError,
        match="Failed to initialize",
    ):
        with lifespan(CONNECTION_STRING):
            pytest.fail("Application should not start")

    pool.close.assert_called_once()
    assert database._pool is None


def test_startup_logs_success(database, mock_pool):
    """Successful startup produces an INFO log."""
    with patch("guardian_layer.utils.connection.logger") as mock_logger:
        database.startup(CONNECTION_STRING)

    mock_logger.info.assert_any_call("PostgreSQL connection pool initialized")


def test_shutdown_logs_success(database, mock_pool):
    """Successful shutdown produces an INFO log."""
    database.startup(CONNECTION_STRING)

    with patch("guardian_layer.utils.connection.logger") as mock_logger:
        database.shutdown()

    mock_logger.info.assert_any_call("PostgreSQL connection pool closed")


def test_lifespan_logs(database, mock_pool):
    """Lifespan produces startup and shutdown logs."""
    with patch("guardian_layer.utils.connection.logger") as mock_logger:
        with lifespan(CONNECTION_STRING):
            pass

    mock_logger.info.assert_any_call("Application database lifespan started")
    mock_logger.info.assert_any_call("Application database lifespan stopped")

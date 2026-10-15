from __future__ import annotations

from collections.abc import Iterator
from threading import Lock
from typing import Any

from psycopg_pool import ConnectionPool

from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


class DatabaseConnection:
    """Manage a single shared PostgreSQL connection pool."""

    _pool: ConnectionPool[Any] | None
    _lock: Lock
    _instance: DatabaseConnection | None = None
    _instance_lock = Lock()

    def __new__(cls) -> DatabaseConnection:
        """Create or return the singleton database manager."""
        with cls._instance_lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._pool = None
                instance._lock = Lock()
                cls._instance = instance

                logger.debug("DatabaseConnection singleton created")
            else:
                logger.debug("Reusing DatabaseConnection singleton")

            return cls._instance

    def __init__(self) -> None:
        """Initialize the manager state in __new__."""
        pass

    def startup(self, connection_string: str) -> None:
        """Create and open the shared connection pool."""
        with self._lock:
            if self._pool is not None:
                logger.warning("Database connection pool is already initialized")
                raise RuntimeError("Database connection pool already initialized")

            logger.info("Initializing PostgreSQL connection pool")

            pool = ConnectionPool(
                conninfo=connection_string,
                min_size=1,
                max_size=10,
                open=False,
            )

            try:
                pool.open(wait=True)
            except Exception:
                logger.exception("Failed to initialize PostgreSQL connection pool")
                pool.close()
                raise

            self._pool = pool
            logger.info("PostgreSQL connection pool initialized")

    @property
    def pool(self) -> ConnectionPool:
        """Return the active shared connection pool."""
        with self._lock:
            if self._pool is None:
                logger.error("Database pool accessed before initialization")
                raise RuntimeError("Database pool is not initialized")

            logger.debug("Accessing shared PostgreSQL pool")
            return self._pool

    def shutdown(self) -> None:
        """Close the shared PostgreSQL connection pool."""
        with self._lock:
            if self._pool is None:
                logger.debug("Database shutdown skipped: no active pool")
                return

            logger.info("Closing PostgreSQL connection pool")

            try:
                self._pool.close()
            except Exception:
                logger.exception("Failed to close PostgreSQL connection pool")
                raise

            self._pool = None
            logger.info("PostgreSQL connection pool closed")


def lifespan(connection_string: str) -> Iterator[None]:
    """Manage database startup and shutdown for the application."""
    database = DatabaseConnection()

    database.startup(connection_string)

    try:
        logger.info("Application database lifespan started")
        yield
    finally:
        logger.info("Application database lifespan stopping")
        database.shutdown()

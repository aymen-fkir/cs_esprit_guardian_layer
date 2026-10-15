from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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

    @classmethod
    def _reset_for_tests(cls) -> None:
        """Reset singleton state for isolated unit tests."""
        with cls._instance_lock:
            if cls._instance is not None:
                try:
                    cls._instance.shutdown()
                finally:
                    cls._instance = None

    def startup(
        self,
        connection_string: str,
        min_size: int = 1,
        max_size: int = 10,
        timeout: float = 10.0,
    ) -> None:
        """Initialize the shared PostgreSQL connection pool."""
        with self._lock:
            if self._pool is not None:
                raise RuntimeError("Database connection pool already initialized")

            pool = ConnectionPool(
                conninfo=connection_string,
                min_size=min_size,
                max_size=max_size,
                timeout=timeout,
                check=ConnectionPool.check_connection,
                name="guardian-layer-pool",
                open=False,
            )

            try:
                pool.open(wait=True)
            except Exception as exc:
                try:
                    pool.close()
                except Exception:
                    logger.exception("Failed to clean up connection pool")

                raise RuntimeError(
                    "Failed to initialize PostgreSQL connection pool"
                ) from exc

            self._pool = pool
            logger.info("PostgreSQL connection pool initialized")

    @property
    def pool(self) -> ConnectionPool[Any]:
        """Return the active shared PostgreSQL connection pool."""
        pool = self._pool

        if pool is None:
            raise RuntimeError("Database pool is not initialized")

        return pool

    def shutdown(self) -> None:
        """Close the shared PostgreSQL connection pool."""
        with self._lock:
            pool = self._pool

            if pool is None:
                return

            try:
                pool.close()
            finally:
                self._pool = None

            logger.info("PostgreSQL connection pool closed")


@contextmanager
def lifespan(
    connection_string: str,
    min_size: int = 1,
    max_size: int = 10,
    timeout: float = 10.0,
) -> Iterator[None]:
    """Manage PostgreSQL startup and shutdown."""
    database = DatabaseConnection()

    database.startup(
        connection_string=connection_string,
        min_size=min_size,
        max_size=max_size,
        timeout=timeout,
    )

    try:
        logger.info("Application database lifespan started")
        yield
    finally:
        database.shutdown()
        logger.info("Application database lifespan stopped")

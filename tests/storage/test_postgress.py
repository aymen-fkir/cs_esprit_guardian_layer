from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
from psycopg import sql
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from guardian_layer.storage.connections.postgress import Postgress
from guardian_layer.utils.connection import DatabaseConnection
from guardian_layer.utils.schema import (
    Anomalies,
    Metadata,
    Sensor,
    SensorSummary,
    Verdict,
)


@pytest.fixture
def storage():
    """Create a storage instance without opening PostgreSQL."""
    return Postgress()


@pytest.fixture
def sensor():
    """Create a valid sensor reading."""
    return Sensor(
        sensor_id="sensor-1",
        cluster_id="temperature",
        value=25.0,
        unit="C",
        timestamp=datetime(2026, 10, 15, 9, 0),
        metadata=Metadata(
            lat=36.8,
            lon=10.18,
            packet_order=1,
            type="temperature",
            lower_range=-20,
            upper_range=60,
        ),
    )


@pytest.fixture
def summary():
    """Create a valid sensor summary."""
    return SensorSummary(
        sensor_id="sensor-1",
        cluster="temperature",
        lat=36.8,
        lon=10.18,
        mean=25.0,
        last=26.0,
    )


@pytest.fixture
def verdict():
    """Create a valid anomaly verdict."""
    return Verdict(
        sensor_id="sensor-1",
        score=0.9,
        label=Anomalies.OUT_OF_RANGE,
    )


@pytest.fixture
def mock_pool(storage):
    """Replace storage pool with an in-memory mock."""
    pool = MagicMock()

    cursor = (
        pool.connection.return_value.__enter__.return_value.cursor.return_value
        .__enter__.return_value
    )
    with patch.object(
        Postgress,
        "pool",
        property(lambda self: pool),
    ):
        yield pool, cursor


# --------------------------------------------------
# TABLE RESOLUTION
# --------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (Sensor, "sensors"),
        (SensorSummary, "sensor_summaries"),
        (Verdict, "verdicts"),
    ],
)
def test_get_table_by_class(storage, model, expected):
    """Resolve supported classes to database tables."""
    assert storage._get_table(model) == expected


def test_get_table_by_instance(
    storage,
    sensor,
    summary,
    verdict,
):
    """Resolve supported model instances."""
    assert storage._get_table(sensor) == "sensors"
    assert storage._get_table(summary) == "sensor_summaries"
    assert storage._get_table(verdict) == "verdicts"


def test_get_table_subclass(storage):
    """Support subclasses of registered models."""

    class TemperatureSensor(Sensor):
        pass

    assert storage._get_table(TemperatureSensor) == "sensors"


def test_get_table_subclass_instance(storage, sensor):
    """Support instances of subclasses."""

    class TemperatureSensor(Sensor):
        pass

    custom_sensor = TemperatureSensor(**sensor.model_dump())

    assert storage._get_table(custom_sensor) == "sensors"


def test_get_table_unsupported_class(storage):
    """Reject unsupported classes."""
    with pytest.raises(ValueError, match="Unsupported model"):
        storage._get_table(str)


def test_get_table_unsupported_instance(storage):
    """Reject unsupported instances."""
    with pytest.raises(ValueError, match="Unsupported model"):
        storage._get_table("invalid")


# --------------------------------------------------
# SERIALIZATION / DESERIALIZATION
# --------------------------------------------------


def test_serialize_sensor(storage, sensor):
    """Convert Sensor into JSON-compatible data."""
    result = storage._serialize(sensor)

    assert isinstance(result, dict)
    assert result["sensor_id"] == "sensor-1"
    assert result["value"] == 25.0
    assert result["timestamp"] == "2026-10-15T09:00:00"
    assert result["metadata"]["lat"] == 36.8


def test_deserialize_sensor(storage, sensor):
    """Restore Sensor and datetime from serialized data."""
    payload = storage._serialize(sensor)

    result = storage._deserialize(Sensor, payload)

    assert isinstance(result, Sensor)
    assert isinstance(result.timestamp, datetime)
    assert isinstance(result.metadata, Metadata)
    assert result == sensor


def test_serialize_summary(storage, summary):
    """Serialize SensorSummary dataclass."""
    result = storage._serialize(summary)

    assert result["sensor_id"] == "sensor-1"
    assert result["mean"] == 25.0
    assert result["last"] == 26.0


def test_deserialize_summary(storage, summary):
    """Restore SensorSummary dataclass."""
    payload = storage._serialize(summary)

    result = storage._deserialize(SensorSummary, payload)

    assert isinstance(result, SensorSummary)
    assert result == summary


def test_serialize_verdict(storage, verdict):
    """Serialize anomaly enum as its JSON value."""
    result = storage._serialize(verdict)

    assert result["sensor_id"] == "sensor-1"
    assert result["score"] == 0.9
    assert result["label"] == "out_of_range"


def test_deserialize_verdict(storage, verdict):
    """Restore anomaly string to Anomalies enum."""
    payload = storage._serialize(verdict)

    result = storage._deserialize(Verdict, payload)

    assert isinstance(result, Verdict)
    assert result == verdict
    assert result.label is Anomalies.OUT_OF_RANGE


def test_verdict_without_anomaly(storage):
    """Support Verdict with a None label."""
    verdict = Verdict(
        sensor_id="sensor-1",
        score=0.1,
        label=None,
    )

    payload = storage._serialize(verdict)
    result = storage._deserialize(Verdict, payload)

    assert payload["label"] is None
    assert result.label is None


def test_deserialize_missing_field(storage):
    """Reject incomplete JSON data."""
    with pytest.raises(ValidationError):
        storage._deserialize(
            Verdict,
            {
                "sensor_id": "sensor-1",
                "score": 0.9,
            },
        )


def test_deserialize_invalid_enum(storage):
    """Reject unknown anomaly labels."""
    with pytest.raises(ValidationError):
        storage._deserialize(
            Verdict,
            {
                "sensor_id": "sensor-1",
                "score": 0.9,
                "label": "invalid_anomaly",
            },
        )


def test_serialize_unsupported_type(storage):
    """Reject unsupported model instances."""
    with pytest.raises(ValueError):
        storage._serialize("invalid")


# --------------------------------------------------
# SHARED CONNECTION POOL
# --------------------------------------------------


def test_storage_uses_singleton():
    """Different storage instances share the connection manager."""
    storage1 = Postgress()
    storage2 = Postgress()

    assert storage1._database is storage2._database


def test_storage_pool_property(storage):
    """Access the pool through the connection manager."""
    fake_pool = MagicMock()

    with patch.object(
        DatabaseConnection,
        "pool",
        property(lambda self: fake_pool),
    ):
        assert storage.pool is fake_pool


def test_pool_before_startup(storage):
    """Using storage before startup must fail."""
    with patch.object(
        DatabaseConnection,
        "pool",
        property(
            lambda self: (_ for _ in ()).throw(
                RuntimeError("Database pool is not initialized")
            )
        ),
    ):
        with pytest.raises(RuntimeError, match="not initialized"):
            _ = storage.pool


# --------------------------------------------------
# SQL EXECUTION
# --------------------------------------------------


def test_execute_with_fetch(storage, mock_pool):
    """Execute a query and return a fetched row."""
    pool, cursor = mock_pool

    cursor.fetchone.return_value = (42,)
    cursor.rowcount = 1

    query = sql.SQL("SELECT id FROM sensors WHERE id = %s")

    row, count = storage._execute(
        query,
        (42,),
        fetch=True,
    )

    assert row == (42,)
    assert count == 1

    cursor.execute.assert_called_once_with(query, (42,))
    cursor.fetchone.assert_called_once()
    pool.connection.assert_called_once()


def test_execute_without_fetch(storage, mock_pool):
    """Do not fetch results for non-returning queries."""
    _, cursor = mock_pool

    cursor.rowcount = 1

    query = sql.SQL("DELETE FROM sensors WHERE id = %s")

    row, count = storage._execute(query, (42,))

    assert row is None
    assert count == 1

    cursor.execute.assert_called_once_with(query, (42,))
    cursor.fetchone.assert_not_called()


def test_execute_database_failure(storage, mock_pool):
    """Propagate SQL execution errors."""
    _, cursor = mock_pool

    cursor.execute.side_effect = RuntimeError("SQL failed")

    with pytest.raises(RuntimeError, match="SQL failed"):
        storage._execute(sql.SQL("SELECT 1"))


def test_check_affected_rows_success(storage):
    """Allow operations that affected database records."""
    assert storage._check_affected_rows(1, 42, "sensors") is None


def test_check_affected_rows_not_found(storage):
    """Raise LookupError when no rows were affected."""
    with pytest.raises(
        LookupError,
        match="Record 42 not found in sensors",
    ):
        storage._check_affected_rows(0, 42, "sensors")


# --------------------------------------------------
# CREATE
# --------------------------------------------------


def test_create_success(storage, sensor):
    """Return the ID generated by PostgreSQL."""
    with patch.object(
        storage,
        "_execute",
        return_value=((42,), 1),
    ) as execute:
        result = storage.create(sensor)

    assert result == 42

    execute.assert_called_once()
    args, kwargs = execute.call_args

    assert kwargs["fetch"] is True
    assert isinstance(args[1][0], Jsonb)
    assert args[1][0].obj["sensor_id"] == "sensor-1"


def test_create_without_returned_id(storage, sensor):
    """Reject an insert that does not return an ID."""
    with patch.object(
        storage,
        "_execute",
        return_value=(None, 0),
    ):
        with pytest.raises(
            RuntimeError,
            match="Insert returned no ID",
        ):
            storage.create(sensor)


def test_create_database_error(storage, sensor):
    """Propagate database insertion failures."""
    with patch.object(
        storage,
        "_execute",
        side_effect=RuntimeError("Insert failed"),
    ):
        with pytest.raises(RuntimeError, match="Insert failed"):
            storage.create(sensor)


# --------------------------------------------------
# GET
# --------------------------------------------------


@pytest.mark.parametrize(
    "model_name",
    [
        "sensor",
        "summary",
        "verdict",
    ],
)
def test_get_success(storage, model_name, request):
    """Retrieve and deserialize each supported model."""
    model = request.getfixturevalue(model_name)
    payload = storage._serialize(model)

    with patch.object(
        storage,
        "_execute",
        return_value=((payload,), 1),
    ):
        result = storage.get(type(model), 42)

    assert result == model


def test_get_not_found(storage):
    """Raise LookupError for an unknown record."""
    with patch.object(
        storage,
        "_execute",
        return_value=(None, 0),
    ):
        with pytest.raises(
            LookupError,
            match="Record 999 not found",
        ):
            storage.get(Sensor, 999)


def test_get_invalid_data(storage):
    """Reject malformed database JSON."""
    with patch.object(
        storage,
        "_execute",
        return_value=(({"invalid": True},), 1),
    ):
        with pytest.raises(ValidationError):
            storage.get(Sensor, 42)


def test_get_database_error(storage):
    """Propagate database read failures."""
    with patch.object(
        storage,
        "_execute",
        side_effect=RuntimeError("Select failed"),
    ):
        with pytest.raises(RuntimeError, match="Select failed"):
            storage.get(Sensor, 42)


# --------------------------------------------------
# UPDATE
# --------------------------------------------------


def test_update_success(storage, sensor):
    """Update an existing record."""
    with patch.object(
        storage,
        "_execute",
        return_value=(None, 1),
    ) as execute:
        result = storage.update(sensor, 42)

    assert result is None

    args, _ = execute.call_args

    assert isinstance(args[1][0], Jsonb)
    assert args[1][1] == 42


def test_update_not_found(storage, sensor):
    """Raise LookupError when no record was updated."""
    with patch.object(
        storage,
        "_execute",
        return_value=(None, 0),
    ):
        with pytest.raises(
            LookupError,
            match="Record 999 not found",
        ):
            storage.update(sensor, 999)


def test_update_database_error(storage, sensor):
    """Propagate database update failures."""
    with patch.object(
        storage,
        "_execute",
        side_effect=RuntimeError("Update failed"),
    ):
        with pytest.raises(RuntimeError, match="Update failed"):
            storage.update(sensor, 42)


# --------------------------------------------------
# DELETE
# --------------------------------------------------


def test_delete_success(storage):
    """Delete an existing record."""
    with patch.object(
        storage,
        "_execute",
        return_value=(None, 1),
    ) as execute:
        result = storage.delete(Sensor, 42)

    assert result is None

    args, _ = execute.call_args

    assert args[1] == (42,)


def test_delete_not_found(storage):
    """Raise LookupError for an unknown record."""
    with patch.object(
        storage,
        "_execute",
        return_value=(None, 0),
    ):
        with pytest.raises(
            LookupError,
            match="Record 999 not found",
        ):
            storage.delete(Sensor, 999)


def test_delete_database_error(storage):
    """Propagate database deletion failures."""
    with patch.object(
        storage,
        "_execute",
        side_effect=RuntimeError("Delete failed"),
    ):
        with pytest.raises(RuntimeError, match="Delete failed"):
            storage.delete(Sensor, 42)


# --------------------------------------------------
# BATCH INSERTION
# --------------------------------------------------


def test_create_batch_empty(storage, mock_pool):
    """An empty batch must not access the database."""
    pool, _ = mock_pool

    assert storage.create_batch([]) == []

    pool.connection.assert_not_called()


def test_create_batch_success(storage, sensor, mock_pool):
    """Insert multiple records using one query."""
    pool, cursor = mock_pool

    cursor.fetchall.return_value = [
        (1,),
        (2,),
        (3,),
    ]

    result = storage.create_batch(
        [
            sensor,
            sensor,
            sensor,
        ]
    )

    assert result == [1, 2, 3]

    pool.connection.assert_called_once()
    cursor.execute.assert_called_once()
    cursor.fetchall.assert_called_once()


def test_create_batch_mixed_models(
    storage,
    sensor,
    verdict,
    mock_pool,
):
    """Reject a batch targeting multiple tables."""
    pool, _ = mock_pool

    with pytest.raises(
        ValueError,
        match="same table",
    ):
        storage.create_batch([sensor, verdict])

    pool.connection.assert_not_called()


def test_create_batch_large_batch(
    storage,
    sensor,
    mock_pool,
):
    """Split 502 records into two SQL statements."""
    pool, cursor = mock_pool

    cursor.fetchall.side_effect = [
        [(i,) for i in range(1, 501)],
        [(501,), (502,)],
    ]

    result = storage.create_batch([sensor] * 502)

    assert result == list(range(1, 503))
    assert cursor.execute.call_count == 2
    assert cursor.fetchall.call_count == 2
    pool.connection.assert_called_once()


def test_create_batch_wrong_id_count(
    storage,
    sensor,
    mock_pool,
):
    """Reject a batch with missing returned IDs."""
    pool, cursor = mock_pool

    cursor.fetchall.return_value = [(1,)]

    with pytest.raises(
        RuntimeError,
        match="unexpected number of IDs",
    ):
        storage.create_batch([sensor, sensor])

    pool.connection.assert_called_once()


def test_create_batch_database_failure(
    storage,
    sensor,
    mock_pool,
):
    """Propagate batch insertion failures."""
    _, cursor = mock_pool

    cursor.execute.side_effect = RuntimeError("Insert failed")

    with pytest.raises(RuntimeError, match="Insert failed"):
        storage.create_batch([sensor])


def test_create_batch_error_rolls_back(
    storage,
    sensor,
    mock_pool,
):
    """An insertion failure exits the transaction with an error."""
    pool, cursor = mock_pool

    cursor.execute.side_effect = RuntimeError("Insert failed")

    with pytest.raises(RuntimeError, match="Insert failed"):
        storage.create_batch([sensor])

    connection = pool.connection.return_value

    args = connection.__exit__.call_args.args

    assert args[0] is RuntimeError
    assert isinstance(args[1], RuntimeError)


def test_create_batch_logs_success(
    storage,
    sensor,
    mock_pool,
):
    """Verify batch insertion produces the expected log."""
    _, cursor = mock_pool

    cursor.fetchall.return_value = [(1,), (2,)]

    with patch("guardian_layer.storage.connections.postgress.logger") as mock_logger:
        result = storage.create_batch([sensor, sensor])

    assert result == [1, 2]

    mock_logger.info.assert_called_once_with(
        "Successfully inserted %d records into %s",
        2,
        "sensors",
    )

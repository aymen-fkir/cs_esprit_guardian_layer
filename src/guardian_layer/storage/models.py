"""SQLAlchemy models for Guardian Layer storage."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


record_id_type = BigInteger().with_variant(Integer, "sqlite")
json_type = JSON().with_variant(JSONB, "postgresql")


class RawReading(Base):
    """Original sensor message stored as JSON."""

    __tablename__ = "raw_readings"

    id: Mapped[int] = mapped_column(record_id_type, primary_key=True)
    data: Mapped[dict[str, Any]] = mapped_column(json_type, nullable=False)


class ProcessedReading(Base):
    """Validated and processed sensor reading."""

    __tablename__ = "processed_readings"
    __table_args__ = (
        Index("ix_processed_readings_sensor_timestamp", "sensor_id", "timestamp"),
        Index("ix_processed_readings_raw_reading_id", "raw_reading_id"),
    )

    id: Mapped[int] = mapped_column(record_id_type, primary_key=True)
    raw_reading_id: Mapped[int] = mapped_column(
        ForeignKey("raw_readings.id"), nullable=False, unique=True
    )
    sensor_id: Mapped[str] = mapped_column(String(255), nullable=False)
    cluster_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(64), nullable=False)
    sensor_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        "metadata", json_type, nullable=True
    )
    quality_flags: Mapped[list[str] | None] = mapped_column(json_type, nullable=True)
    processed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class TransformedWindow(Base):
    """Features extracted from a sensor time window."""

    __tablename__ = "transformed_windows"
    __table_args__ = (
        UniqueConstraint(
            "sensor_id",
            "window_end",
            name="uq_transformed_windows_sensor_end",
        ),
        Index("ix_transformed_windows_sensor_end", "sensor_id", "window_end"),
    )

    id: Mapped[int] = mapped_column(record_id_type, primary_key=True)
    sensor_id: Mapped[str] = mapped_column(String(255), nullable=False)
    window_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    window_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    features: Mapped[dict[str, Any]] = mapped_column(json_type, nullable=False)
    transformed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ModelOutput(Base):
    """Model prediction for a transformed window."""

    __tablename__ = "model_outputs"
    __table_args__ = (
        UniqueConstraint(
            "transformed_window_id",
            "model_name",
            "model_version",
            name="uq_model_outputs_window_model_version",
        ),
        Index("ix_model_outputs_sensor_end", "sensor_id", "window_end"),
        Index("ix_model_outputs_transformed_window_id", "transformed_window_id"),
    )

    id: Mapped[int] = mapped_column(record_id_type, primary_key=True)
    transformed_window_id: Mapped[int] = mapped_column(
        ForeignKey("transformed_windows.id"), nullable=False
    )
    sensor_id: Mapped[str] = mapped_column(String(255), nullable=False)
    window_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    score: Mapped[float] = mapped_column(Float, nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    mlflow_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ModelFeatureSource(Base):
    """Feature source registered for a model version."""

    __tablename__ = "model_feature_sources"
    __table_args__ = (
        UniqueConstraint(
            "model_name",
            "model_version",
            "source_table",
            name="uq_model_feature_sources_model_version_table",
        ),
    )

    id: Mapped[int] = mapped_column(record_id_type, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    source_table: Mapped[str] = mapped_column(String(128), nullable=False)
    feature_keys: Mapped[list[str]] = mapped_column(json_type, nullable=False)
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class DatasetBuildCheckpoint(Base):
    """Incremental cursor for dataset builds (#140), one row per horizon."""

    __tablename__ = "dataset_build_checkpoints"
    __table_args__ = (
        UniqueConstraint("horizon", name="uq_dataset_build_checkpoints_horizon"),
    )

    id: Mapped[int] = mapped_column(record_id_type, primary_key=True)
    horizon: Mapped[str] = mapped_column(String(32), nullable=False)
    last_window_end: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_id: Mapped[int | None] = mapped_column(record_id_type, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class DatasetBuildArtifact(Base):
    """Metadata for a Parquet dataset uploaded to Storage (#140)."""

    __tablename__ = "dataset_build_artifacts"

    id: Mapped[int] = mapped_column(record_id_type, primary_key=True)
    uri: Mapped[str] = mapped_column(String(1024), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    horizon: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_schema: Mapped[list[str]] = mapped_column(json_type, nullable=False)
    label_model: Mapped[str] = mapped_column(String(255), nullable=False)
    label_model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    row_counts_split: Mapped[dict[str, int]] = mapped_column(json_type, nullable=False)
    row_counts_class: Mapped[dict[str, int]] = mapped_column(json_type, nullable=False)
    time_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    time_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

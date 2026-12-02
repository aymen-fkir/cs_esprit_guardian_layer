"""Resolve and register required feature keys for a labeling model."""

from __future__ import annotations

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from guardian_layer.storage.models import ModelFeatureSource


class FeatureRegistry:
    """Looks up or seeds ``model_feature_sources`` rows."""

    def resolve(
        self,
        engine: Engine,
        *,
        model_name: str,
        model_version: str,
        source_table: str,
        fallback_keys: list[str],
    ) -> list[str]:
        """Prefer registered keys; else use fallback_keys."""
        stmt = select(ModelFeatureSource).where(
            ModelFeatureSource.model_name == model_name,
            ModelFeatureSource.model_version == model_version,
            ModelFeatureSource.source_table == source_table,
        )
        with Session(engine) as session:
            row = session.scalars(stmt).first()
            if row is not None and row.feature_keys:
                return list(row.feature_keys)
        return list(fallback_keys)

    def register(
        self,
        engine: Engine,
        *,
        model_name: str,
        model_version: str,
        source_table: str,
        feature_keys: list[str],
    ) -> None:
        """Insert a registry row when none exists for this model/version/table."""
        stmt = select(ModelFeatureSource).where(
            ModelFeatureSource.model_name == model_name,
            ModelFeatureSource.model_version == model_version,
            ModelFeatureSource.source_table == source_table,
        )
        with Session(engine) as session:
            if session.scalars(stmt).first() is not None:
                return
            session.add(
                ModelFeatureSource(
                    model_name=model_name,
                    model_version=model_version,
                    source_table=source_table,
                    feature_keys=list(feature_keys),
                )
            )
            session.commit()

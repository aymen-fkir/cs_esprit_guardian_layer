"""Builder contract for the dataset builder registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.schema import Horizon

if TYPE_CHECKING:
    from guardian_layer.ai.dataset_builder.pipeline.labeling import Labeler
    from guardian_layer.ai.dataset_builder.pipeline.service import DatasetBuildService
    from guardian_layer.ai.dataset_builder.schema import DatasetBuildResult
    from guardian_layer.ai.dataset_builder.storage.upload import Uploader
    from guardian_layer.ai.dataset_builder.storage.verify import ObjectVerifier


class DatasetBuilder(ABC):
    """One registered builder type; selected by explicit name via the factory."""

    def __init__(self, service: DatasetBuildService) -> None:
        self._service = service

    @abstractmethod
    def build(
        self,
        horizon: Horizon,
        end_time: datetime,
        *,
        engine: Engine,
        uploader: Uploader,
        verifier: ObjectVerifier,
        labeler: Labeler | None = None,
        register_schema: bool = True,
    ) -> DatasetBuildResult:
        """Prepare, write and record one dataset for ``horizon``."""

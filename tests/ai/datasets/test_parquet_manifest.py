import math

import pytest
from pydantic import ValidationError

from guardian_layer.models import ParquetManifest, SourceEntry
from guardian_layer.utils.dataset_config import DatasetSettings


def test_parquet_reading_is_off_by_default():
    assert DatasetSettings().parquet.root is None


def test_a_manifest_round_trips_through_json():
    entry = SourceEntry(
        rows=3,
        sensors=1,
        start=0.0,
        end=60.0,
        bytes=10,
        loader={"folder": "x"},
        cuts=[(745, 2), (1801, 24)],
    )
    manifest = ParquetManifest(sources={"src": entry})
    assert ParquetManifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_a_nan_span_is_rejected():
    with pytest.raises(ValidationError):
        SourceEntry(rows=0, sensors=0, start=math.nan, end=0.0, bytes=0, loader={})

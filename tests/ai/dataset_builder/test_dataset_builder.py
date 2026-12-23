"""Offline acceptance tests for #140 (no live Supabase required)."""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest
from dataset_builder_fakes import (
    START,
    MemoryObjectVerifier,
    MemoryUploader,
    StubLabeler,
    seed_readings,
)
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder import (
    InsufficientDataError,
    MissingFeaturesError,
    build_dataset,
)
from guardian_layer.ai.dataset_builder.errors import (
    ConcurrentBuildError,
    EmptySplitError,
    UnsplittableDataError,
    UploadVerificationError,
)
from guardian_layer.ai.dataset_builder.pipeline.checkpoint import CheckpointStore
from guardian_layer.ai.dataset_builder.pipeline.parquet_io import ParquetSerializer
from guardian_layer.ai.dataset_builder.pipeline.service import default_service
from guardian_layer.ai.dataset_builder.pipeline.split import ChronologicalSplitter
from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow
from guardian_layer.storage import (
    DatasetBuildArtifact,
    DatasetBuildCheckpoint,
    ModelFeatureSource,
    create_schema,
)

FEATURE_KEYS = ["mean", "sample_count"]


def _memory(*, fail_next: bool = False) -> tuple[MemoryUploader, MemoryObjectVerifier]:
    uploader = MemoryUploader(fail_next=fail_next)
    return uploader, MemoryObjectVerifier(uploader.objects)


@pytest.fixture
def engine():
    eng = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(eng)
    return eng


def _build(engine, end: datetime, **kwargs):
    """build_dataset("short", ...) with in-memory storage and the stub labeler."""
    uploader, verifier = kwargs.pop("storage", None) or _memory()
    kwargs.setdefault("labeler", StubLabeler(keys=FEATURE_KEYS))
    return build_dataset(
        kwargs.pop("horizon", "short"),
        end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        **kwargs,
    )


def _row_count(engine, model) -> int:
    with Session(engine) as session:
        return len(session.scalars(select(model)).all())


def _utc(moment: datetime) -> datetime:
    # SQLite hands timestamps back without a zone; they were written as UTC
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def test_build_happy_path_and_metadata(engine) -> None:
    end = seed_readings(engine, hours=10)  # 20 half-hour windows x 3 sensors
    uploader, verifier = _memory()
    result = _build(engine, end, storage=(uploader, verifier))
    assert result.row_count == 60
    assert result.label_model == "stub"
    assert result.label_model_version == "stub-v1"
    assert result.feature_schema == FEATURE_KEYS
    assert sum(result.row_counts_split.values()) == 60
    assert "normal" in result.row_counts_class
    assert (result.time_start, result.time_end) == (START, end)
    assert result.uri.startswith("memory://")
    assert len(uploader.objects) == 1

    with Session(engine) as session:
        cp = session.scalars(select(DatasetBuildCheckpoint)).one()
        assert cp.horizon == "short"
        assert cp.last_window_end is not None
        assert _utc(cp.last_window_end) == end
        arts = session.scalars(select(DatasetBuildArtifact)).all()
        assert len(arts) == 1
        assert arts[0].content_hash == result.content_hash


def test_features_come_from_processed_readings(engine) -> None:
    end = seed_readings(engine, hours=4)
    uploader, verifier = _memory()
    _build(engine, end, storage=(uploader, verifier))
    table = pq.read_table(io.BytesIO(next(iter(uploader.objects.values()))))
    assert table.num_rows == 24  # 8 windows x 3 sensors
    assert set(table.column("sensor_id").to_pylist()) == {"s0", "s1", "s2"}
    # 30 readings a minute apart in each half-hour window
    assert set(table.column("feat_sample_count").to_pylist()) == {30.0}
    # s2 reads around 3.0, s0 around 1.0: the features are the real readings'
    means = dict(
        zip(
            table.column("sensor_id").to_pylist(),
            table.column("feat_mean").to_pylist(),
            strict=True,
        )
    )
    assert means["s2"] != means["s0"]


def test_unfinished_window_is_left_for_the_next_build(engine) -> None:
    seed_readings(engine, hours=10)
    result = _build(engine, START + timedelta(hours=9, minutes=45))
    assert result.row_count == 57  # 19 whole windows x 3 sensors
    assert result.time_end == START + timedelta(hours=9, minutes=30)


def _long_labeler() -> StubLabeler:
    return StubLabeler(
        keys=["lw_trend_scatter_ratio", "sample_count"], window_seconds=86400.0
    )


def test_long_build_waits_for_seven_days(engine) -> None:
    end = seed_readings(engine, hours=144, sensors=2, step_seconds=600.0)
    with pytest.raises(InsufficientDataError):
        _build(engine, end, horizon="long", labeler=_long_labeler())
    end = seed_readings(engine, hours=24, start=end, sensors=2, step_seconds=600.0)
    result = _build(engine, end, horizon="long", labeler=_long_labeler())
    assert result.time_end - result.time_start == timedelta(hours=168)
    assert result.row_counts_split == {"train": 10, "val": 2, "test": 2}


def test_gap_that_empties_a_split_keeps_the_cursor(engine) -> None:
    # readings on days 1 and 7 only: 168 h covered, two window ends, no val
    seed_readings(engine, hours=24, sensors=2, step_seconds=600.0)
    day7 = START + timedelta(days=6)
    end = seed_readings(engine, hours=24, start=day7, sensors=2, step_seconds=600.0)
    with pytest.raises(EmptySplitError) as empty:
        _build(engine, end, horizon="long", labeler=_long_labeler())
    assert empty.value.missing == ["val"]
    assert empty.value.timestamps == 2
    assert _row_count(engine, DatasetBuildCheckpoint) == 0
    assert _row_count(engine, DatasetBuildArtifact) == 0


def test_missing_features_raises(engine) -> None:
    end = seed_readings(engine, hours=5)
    with pytest.raises(MissingFeaturesError) as missing:
        _build(engine, end, labeler=StubLabeler(keys=["mean", "no_such_feature"]))
    assert missing.value.missing == ["no_such_feature"]


def test_insufficient_and_empty(engine) -> None:
    with pytest.raises(InsufficientDataError) as empty:
        _build(engine, START + timedelta(days=1))
    assert empty.value.available == timedelta(0)

    end = seed_readings(engine, hours=2)  # 2h < 4h
    with pytest.raises(InsufficientDataError) as short:
        _build(engine, end)
    assert short.value.available == timedelta(hours=2)
    assert short.value.available < short.value.required


class _AllNormal(StubLabeler):
    def label(self, rows: list[WindowRow]) -> list[LabeledRow]:
        return [
            LabeledRow(
                window=r,
                score=0.05,
                label="normal",
                model_name=self.model_name,
                model_version=self.model_version,
            )
            for r in rows
        ]


def test_single_class_counts_recorded(engine) -> None:
    end = seed_readings(engine, hours=6)
    result = _build(engine, end, labeler=_AllNormal(keys=FEATURE_KEYS))
    assert result.row_counts_class == {"normal": 36}


def test_checkpoint_not_advanced_on_failed_upload(engine) -> None:
    end = seed_readings(engine, hours=6)
    with pytest.raises(RuntimeError, match="upload failed"):
        _build(engine, end, storage=_memory(fail_next=True))
    assert _row_count(engine, DatasetBuildCheckpoint) == 0
    assert _row_count(engine, DatasetBuildArtifact) == 0


def test_incremental_resume_no_duplicates(engine) -> None:
    end = seed_readings(engine, hours=8)
    storage = _memory()
    first = _build(engine, end, storage=storage)
    assert first.row_count == 48
    # same end_time again → no window after the checkpoint
    with pytest.raises(InsufficientDataError):
        _build(engine, end, storage=storage)

    # newer readings: only their windows are built, every sensor of each
    later_end = seed_readings(engine, hours=6, start=end)
    second = _build(engine, later_end, storage=storage)
    assert second.row_count == 36
    assert second.time_start == end
    assert first.content_hash != second.content_hash
    assert len(storage[0].objects) == 2


def test_same_inputs_same_hash() -> None:
    hashes = []
    for _ in range(2):
        eng = create_engine("sqlite+pysqlite:///:memory:")
        create_schema(eng)
        end = seed_readings(eng, hours=6)
        hashes.append(_build(eng, end).content_hash)
    assert hashes[0] == hashes[1]


def test_feature_schema_from_registry(engine) -> None:
    end = seed_readings(engine, hours=6)
    with Session(engine) as session:
        session.add(
            ModelFeatureSource(
                model_name="stub",
                model_version="stub-v1",
                source_table="processed_readings",
                feature_keys=FEATURE_KEYS,
            )
        )
        session.commit()
    result = _build(
        engine, end, labeler=StubLabeler(keys=["ignored"]), register_schema=False
    )
    assert result.feature_schema == FEATURE_KEYS


class _NeverSeen(MemoryObjectVerifier):
    """A store whose uploads never become visible."""

    def exists(self, *, path: str) -> bool:
        return False


def test_rerun_after_crash_between_upload_and_persist(engine) -> None:
    end = seed_readings(engine, hours=6)
    storage = _memory()
    with (
        patch.object(
            CheckpointStore, "commit_build", side_effect=ConnectionError("db")
        ),
        pytest.raises(ConnectionError),
    ):
        _build(engine, end, storage=storage)
    assert len(storage[0].objects) == 1

    _build(engine, end, storage=storage)
    assert len(storage[0].objects) == 1
    assert _row_count(engine, DatasetBuildArtifact) == 1
    assert _row_count(engine, DatasetBuildCheckpoint) == 1


def test_artifact_and_checkpoint_commit_together(engine) -> None:
    end = seed_readings(engine, hours=6)
    with (
        patch.object(CheckpointStore, "_advance", side_effect=ConnectionError("db")),
        pytest.raises(ConnectionError),
    ):
        _build(engine, end)
    assert _row_count(engine, DatasetBuildArtifact) == 0
    assert _row_count(engine, DatasetBuildCheckpoint) == 0


def test_unverified_upload_raises(engine) -> None:
    end = seed_readings(engine, hours=6)
    uploader = MemoryUploader()
    with pytest.raises(UploadVerificationError):
        _build(engine, end, storage=(uploader, _NeverSeen(uploader.objects)))
    assert _row_count(engine, DatasetBuildCheckpoint) == 0


def test_concurrent_build_is_rejected(engine) -> None:
    end = seed_readings(engine, hours=6)
    labeler = StubLabeler(keys=FEATURE_KEYS)
    service = default_service()
    stale = service.prepare("short", end, engine=engine, labeler=labeler)
    # another run commits between this run's read and its save
    _build(engine, end, labeler=labeler)
    with pytest.raises(ConcurrentBuildError):
        service.persist(engine, stale, uri="memory://x", content_hash="0" * 64)
    assert _row_count(engine, DatasetBuildArtifact) == 1


def _rows_at(stamps: int, sensors: int) -> list[LabeledRow]:
    rows = []
    for t in range(stamps):
        end = START + timedelta(hours=t)
        for s in range(sensors):
            window = WindowRow(
                sensor_id=f"s{s}",
                window_start=end - timedelta(seconds=20),
                window_end=end,
                features={"mean": 1.0, "sample_count": 10.0},
            )
            rows.append(
                LabeledRow(
                    window=window,
                    score=0.1,
                    label="normal",
                    model_name="stub",
                    model_version="stub-v1",
                )
            )
    return rows


def test_chronological_test_after_train_val() -> None:
    split_rows = ChronologicalSplitter().split(_rows_at(stamps=10, sensors=1))
    train_val_max = max(
        r.labeled.window.window_end for r in split_rows if r.split in ("train", "val")
    )
    assert all(
        r.labeled.window.window_end > train_val_max
        for r in split_rows
        if r.split == "test"
    )


def test_split_never_shares_a_timestamp_across_splits() -> None:
    # 4 sensors x 5 stamps: the 70% cut (row 14) lands inside the 4th stamp
    split_rows = ChronologicalSplitter().split(_rows_at(stamps=5, sensors=4))
    ends = {
        name: {r.labeled.window.window_end for r in split_rows if r.split == name}
        for name in ("train", "val", "test")
    }
    assert ends["test"]
    assert max(ends["train"] | ends["val"]) < min(ends["test"])
    assert not ends["train"] & ends["val"]


def test_split_one_timestamp_raises() -> None:
    with pytest.raises(UnsplittableDataError):
        ChronologicalSplitter().split(_rows_at(stamps=1, sensors=4))


def test_parquet_hash_prefix_stable() -> None:
    split = ChronologicalSplitter().split(_rows_at(stamps=5, sensors=2))
    serializer = ParquetSerializer()
    a = serializer.serialize(split, FEATURE_KEYS)
    b = serializer.serialize(list(reversed(split)), FEATURE_KEYS)
    assert a.content_hash == b.content_hash
    assert len(a.hash_prefix) == 8


def test_unknown_horizon_raises(engine) -> None:
    with pytest.raises(ValueError, match="horizon"):
        _build(engine, START + timedelta(days=1), horizon="medium")


def test_build_without_a_labeler_is_refused(engine) -> None:
    # #194: no models/ default; the caller passes the production labeler
    uploader, verifier = _memory()
    with pytest.raises(TypeError, match="labeler"):
        build_dataset(  # type: ignore[call-arg]
            "short",
            START + timedelta(days=1),
            engine=engine,
            uploader=uploader,
            verifier=verifier,
        )


def _insert_second_checkpoint(
    self: CheckpointStore,
    session: Session,
    *,
    horizon: str,
    start_window_end: datetime | None,
    last_window_end: datetime,
) -> None:
    # what a first build sees when another first build inserts the row meanwhile
    session.add(
        DatasetBuildCheckpoint(
            horizon=horizon, last_window_end=last_window_end, updated_at=START
        )
    )


def test_two_first_builds_racing_raise_concurrent_build(engine) -> None:
    end = seed_readings(engine, hours=6)
    service = default_service()
    batch = service.prepare("short", end, engine=engine, labeler=StubLabeler())
    with Session(engine) as session:
        session.add(
            DatasetBuildCheckpoint(horizon="short", last_window_end=end, updated_at=end)
        )
        session.commit()
    with (
        patch.object(CheckpointStore, "_advance", _insert_second_checkpoint),
        pytest.raises(ConcurrentBuildError),
    ):
        service.persist(engine, batch, uri="memory://x", content_hash="0" * 64)
    assert _row_count(engine, DatasetBuildArtifact) == 0


@pytest.mark.parametrize("stamps", [2, 3, 4, 7])
def test_split_of_few_timestamps_keeps_test_last_and_non_empty(stamps: int) -> None:
    split_rows = ChronologicalSplitter().split(_rows_at(stamps=stamps, sensors=2))
    assert len(split_rows) == stamps * 2
    by_split = {
        name: [r.labeled.window.window_end for r in split_rows if r.split == name]
        for name in ("train", "val", "test")
    }
    assert by_split["train"]
    assert by_split["test"]
    assert max(by_split["train"] + by_split["val"]) < min(by_split["test"])


def test_split_of_no_rows_is_empty() -> None:
    assert ChronologicalSplitter().split([]) == []


def test_split_of_a_single_row_raises() -> None:
    with pytest.raises(UnsplittableDataError):
        ChronologicalSplitter().split(_rows_at(stamps=1, sensors=1))


def test_split_ratios_that_fill_everything_still_leave_a_test_split() -> None:
    split_rows = ChronologicalSplitter().split(
        _rows_at(stamps=10, sensors=1), train_ratio=0.9, val_ratio=0.1
    )
    assert [r.split for r in split_rows].count("test") == 1

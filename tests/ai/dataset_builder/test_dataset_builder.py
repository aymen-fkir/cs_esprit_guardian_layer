"""Offline acceptance tests for #140 (no live Supabase required)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from dataset_builder_fakes import MemoryObjectVerifier, MemoryUploader, StubLabeler
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder import (
    InsufficientDataError,
    MissingFeaturesError,
    build_dataset,
)
from guardian_layer.ai.dataset_builder.errors import UploadVerificationError
from guardian_layer.ai.dataset_builder.pipeline.checkpoint import CheckpointStore
from guardian_layer.ai.dataset_builder.pipeline.parquet_io import ParquetSerializer
from guardian_layer.ai.dataset_builder.pipeline.split import ChronologicalSplitter
from guardian_layer.storage import (
    DatasetBuildArtifact,
    DatasetBuildCheckpoint,
    ModelFeatureSource,
    TransformedWindow,
    create_schema,
)

FEATURE_KEYS = ["f1", "f2", "sample_count"]


def _memory(*, fail_next: bool = False) -> tuple[MemoryUploader, MemoryObjectVerifier]:
    uploader = MemoryUploader(fail_next=fail_next)
    return uploader, MemoryObjectVerifier(uploader.objects)


@pytest.fixture
def engine():
    eng = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(eng)
    return eng


def _seed_windows(
    engine,
    *,
    n: int = 20,
    start: datetime | None = None,
    step_hours: float = 0.5,
    missing_feature: bool = False,
) -> datetime:
    start = start or datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for i in range(n):
        end = start + timedelta(hours=step_hours * (i + 1))
        features = {"f1": float(i), "f2": float(i) * 0.1, "sample_count": 20.0}
        if missing_feature:
            features.pop("f2")
        rows.append(
            TransformedWindow(
                sensor_id=f"s{i % 3}",
                window_start=end - timedelta(seconds=20),
                window_end=end,
                features=features,
            )
        )
    with Session(engine) as session:
        session.add_all(rows)
        session.commit()
    return start + timedelta(hours=step_hours * n)


def test_build_happy_path_and_metadata(engine) -> None:
    end = _seed_windows(engine, n=20, step_hours=0.5)  # 10h span
    uploader, verifier = _memory()
    result = build_dataset(
        "short",
        end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=StubLabeler(keys=FEATURE_KEYS),
    )
    assert result.row_count == 20
    assert result.label_model == "stub"
    assert result.label_model_version == "stub-v1"
    assert set(result.feature_schema) == set(FEATURE_KEYS)
    assert sum(result.row_counts_split.values()) == 20
    assert "normal" in result.row_counts_class
    assert result.uri.startswith("memory://")
    assert len(uploader.objects) == 1

    with Session(engine) as session:
        cp = session.scalars(select(DatasetBuildCheckpoint)).one()
        assert cp.horizon == "short"
        assert cp.last_id is not None
        arts = session.scalars(select(DatasetBuildArtifact)).all()
        assert len(arts) == 1
        assert arts[0].content_hash == result.content_hash


def test_missing_features_raises(engine) -> None:
    end = _seed_windows(engine, n=10, step_hours=1.0, missing_feature=True)
    with pytest.raises(MissingFeaturesError):
        build_dataset(
            "short",
            end,
            engine=engine,
            uploader=MemoryUploader(),
            verifier=MemoryObjectVerifier({}),
            labeler=StubLabeler(keys=FEATURE_KEYS),
        )


def test_insufficient_and_empty(engine) -> None:
    uploader, verifier = _memory()
    labeler = StubLabeler(keys=FEATURE_KEYS)
    with pytest.raises(InsufficientDataError) as empty:
        build_dataset(
            "short",
            datetime(2026, 1, 2, tzinfo=UTC),
            engine=engine,
            uploader=uploader,
            verifier=verifier,
            labeler=labeler,
        )
    assert empty.value.available == timedelta(0)

    end = _seed_windows(engine, n=4, step_hours=0.5)  # 2h < 4h
    with pytest.raises(InsufficientDataError) as short:
        build_dataset(
            "short",
            end,
            engine=engine,
            uploader=uploader,
            verifier=verifier,
            labeler=labeler,
        )
    assert short.value.available < short.value.required


def test_chronological_test_after_train_val() -> None:
    from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow

    rows = []
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for i in range(10):
        end = base + timedelta(hours=i)
        w = WindowRow(
            id=i + 1,
            sensor_id="s0",
            window_start=end - timedelta(seconds=20),
            window_end=end,
            features={"f1": 1.0, "f2": 2.0, "sample_count": 10.0},
        )
        rows.append(
            LabeledRow(
                window=w,
                score=0.1,
                label="normal",
                model_name="stub",
                model_version="stub-v1",
            )
        )
    split_rows = ChronologicalSplitter().split(rows)
    train_val_max = max(
        r.labeled.window.window_end for r in split_rows if r.split in ("train", "val")
    )
    for r in split_rows:
        if r.split == "test":
            assert r.labeled.window.window_end >= train_val_max


def test_single_class_counts_recorded(engine) -> None:
    end = _seed_windows(engine, n=12, step_hours=0.5)

    class AllNormal(StubLabeler):
        def label(self, rows):  # type: ignore[no-untyped-def]
            from guardian_layer.ai.dataset_builder.schema import LabeledRow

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

    uploader, verifier = _memory()
    result = build_dataset(
        "short",
        end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=AllNormal(keys=FEATURE_KEYS),
    )
    assert result.row_counts_class == {"normal": 12}


def test_checkpoint_not_advanced_on_failed_upload(engine) -> None:
    end = _seed_windows(engine, n=12, step_hours=0.5)
    uploader, verifier = _memory(fail_next=True)
    with pytest.raises(RuntimeError, match="upload failed"):
        build_dataset(
            "short",
            end,
            engine=engine,
            uploader=uploader,
            verifier=verifier,
            labeler=StubLabeler(keys=FEATURE_KEYS),
        )
    with Session(engine) as session:
        assert session.scalars(select(DatasetBuildCheckpoint)).first() is None
        assert session.scalars(select(DatasetBuildArtifact)).first() is None


def test_incremental_resume_no_duplicates(engine) -> None:
    end = _seed_windows(engine, n=16, step_hours=0.5)
    uploader, verifier = _memory()
    labeler = StubLabeler(keys=FEATURE_KEYS)
    first = build_dataset(
        "short",
        end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=labeler,
    )
    # same end_time again → no new windows after checkpoint
    with pytest.raises(InsufficientDataError):
        build_dataset(
            "short",
            end,
            engine=engine,
            uploader=uploader,
            verifier=verifier,
            labeler=labeler,
        )

    # add newer windows and resume
    later_end = _seed_windows(
        engine,
        n=12,
        start=end,
        step_hours=0.5,
    )
    second = build_dataset(
        "short",
        later_end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=labeler,
    )
    assert second.row_count == 12
    assert first.content_hash != second.content_hash
    assert len(uploader.objects) == 2


def test_same_inputs_same_hash(engine) -> None:
    end = _seed_windows(engine, n=12, step_hours=0.5)
    labeler = StubLabeler(keys=FEATURE_KEYS)
    # build twice from fresh DBs with identical seeds
    eng_a = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(eng_a)
    _seed_windows(eng_a, n=12, step_hours=0.5)
    eng_b = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(eng_b)
    _seed_windows(eng_b, n=12, step_hours=0.5)

    up_a, ver_a = _memory()
    up_b, ver_b = _memory()
    a = build_dataset(
        "short", end, engine=eng_a, uploader=up_a, verifier=ver_a, labeler=labeler
    )
    b = build_dataset(
        "short", end, engine=eng_b, uploader=up_b, verifier=ver_b, labeler=labeler
    )
    assert a.content_hash == b.content_hash


def test_feature_schema_from_registry(engine) -> None:
    end = _seed_windows(engine, n=12, step_hours=0.5)
    with Session(engine) as session:
        session.add(
            ModelFeatureSource(
                model_name="stub",
                model_version="stub-v1",
                source_table="transformed_windows",
                feature_keys=FEATURE_KEYS,
            )
        )
        session.commit()
    uploader, verifier = _memory()
    result = build_dataset(
        "short",
        end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=StubLabeler(keys=["ignored"]),
        register_schema=False,
    )
    assert result.feature_schema == FEATURE_KEYS


def test_parquet_hash_prefix_stable() -> None:
    from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow

    base = datetime(2026, 1, 1, tzinfo=UTC)
    labeled = []
    for i in range(5):
        end = base + timedelta(hours=i)
        w = WindowRow(
            id=i + 1,
            sensor_id="s0",
            window_start=end - timedelta(seconds=20),
            window_end=end,
            features={"f1": float(i), "f2": 1.0, "sample_count": 10.0},
        )
        labeled.append(
            LabeledRow(
                window=w,
                score=0.1,
                label="normal",
                model_name="stub",
                model_version="v1",
            )
        )
    split = ChronologicalSplitter().split(labeled)
    serializer = ParquetSerializer()
    a = serializer.serialize(split, FEATURE_KEYS)
    b = serializer.serialize(list(reversed(split)), FEATURE_KEYS)
    assert a.content_hash == b.content_hash
    assert len(a.hash_prefix) == 8


class _NeverSeen(MemoryObjectVerifier):
    """A store whose uploads never become visible."""

    def exists(self, *, path: str) -> bool:
        return False


def _row_count(engine, model) -> int:
    with Session(engine) as session:
        return len(session.scalars(select(model)).all())


def test_rerun_after_crash_between_upload_and_persist(engine) -> None:
    end = _seed_windows(engine, n=12, step_hours=0.5)
    uploader, verifier = _memory()
    labeler = StubLabeler(keys=FEATURE_KEYS)
    args = {"engine": engine, "uploader": uploader, "verifier": verifier}
    with (
        patch.object(
            CheckpointStore, "commit_build", side_effect=ConnectionError("db")
        ),
        pytest.raises(ConnectionError),
    ):
        build_dataset("short", end, labeler=labeler, **args)
    assert len(uploader.objects) == 1

    build_dataset("short", end, labeler=labeler, **args)
    assert len(uploader.objects) == 1
    assert _row_count(engine, DatasetBuildArtifact) == 1
    assert _row_count(engine, DatasetBuildCheckpoint) == 1


def test_artifact_and_checkpoint_commit_together(engine) -> None:
    end = _seed_windows(engine, n=12, step_hours=0.5)
    uploader, verifier = _memory()
    with (
        patch.object(CheckpointStore, "_advance", side_effect=ConnectionError("db")),
        pytest.raises(ConnectionError),
    ):
        build_dataset(
            "short",
            end,
            engine=engine,
            uploader=uploader,
            verifier=verifier,
            labeler=StubLabeler(keys=FEATURE_KEYS),
        )
    assert _row_count(engine, DatasetBuildArtifact) == 0
    assert _row_count(engine, DatasetBuildCheckpoint) == 0


def test_unverified_upload_raises(engine) -> None:
    end = _seed_windows(engine, n=12, step_hours=0.5)
    uploader = MemoryUploader()
    with pytest.raises(UploadVerificationError):
        build_dataset(
            "short",
            end,
            engine=engine,
            uploader=uploader,
            verifier=_NeverSeen(uploader.objects),
            labeler=StubLabeler(keys=FEATURE_KEYS),
        )
    assert _row_count(engine, DatasetBuildCheckpoint) == 0


def _rows_at(stamps: int, sensors: int) -> list:
    from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow

    base = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for t in range(stamps):
        end = base + timedelta(hours=t)
        for s in range(sensors):
            window = WindowRow(
                id=t * sensors + s + 1,
                sensor_id=f"s{s}",
                window_start=end - timedelta(seconds=20),
                window_end=end,
                features={"f1": 1.0, "f2": 2.0, "sample_count": 10.0},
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
    from guardian_layer.ai.dataset_builder.errors import UnsplittableDataError

    with pytest.raises(UnsplittableDataError):
        ChronologicalSplitter().split(_rows_at(stamps=1, sensors=4))


def _late_window(engine, end: datetime) -> None:
    with Session(engine) as session:
        session.add(
            TransformedWindow(
                sensor_id="late",
                window_start=end - timedelta(seconds=20),
                window_end=end,
                features={"f1": 1.0, "f2": 0.1, "sample_count": 20.0},
            )
        )
        session.commit()


def test_late_window_is_picked_up_by_next_build(engine) -> None:
    first_end = _seed_windows(engine, n=20, step_hours=0.5)
    labeler = StubLabeler(keys=FEATURE_KEYS)
    uploader, verifier = _memory()
    build_dataset(
        "short",
        first_end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=labeler,
    )
    # a sensor that flushes late: inserted after the build, window_end before it
    _late_window(engine, first_end - timedelta(hours=1, minutes=10))
    second_end = _seed_windows(engine, n=20, step_hours=0.5, start=first_end)
    second = build_dataset(
        "short",
        second_end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=labeler,
    )
    assert second.row_count == 21


def test_concurrent_build_is_rejected(engine) -> None:
    from guardian_layer.ai.dataset_builder.errors import ConcurrentBuildError
    from guardian_layer.ai.dataset_builder.pipeline.service import default_service

    end = _seed_windows(engine, n=20, step_hours=0.5)
    labeler = StubLabeler(keys=FEATURE_KEYS)
    service = default_service()
    stale = service.prepare("short", end, engine=engine, labeler=labeler)
    uploader, verifier = _memory()
    # another run commits between this run's read and its save
    build_dataset(
        "short",
        end,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=labeler,
    )
    with pytest.raises(ConcurrentBuildError):
        service.persist(engine, stale, uri="memory://x", content_hash="0" * 64)
    assert _row_count(engine, DatasetBuildArtifact) == 1

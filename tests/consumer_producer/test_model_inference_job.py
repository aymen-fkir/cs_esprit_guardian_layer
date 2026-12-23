"""Tests for the model-inference PyFlink job (20 s batching + Async I/O + gRPC)."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import grpc
import grpc.aio
import numpy as np
import pytest
import yaml
from pyflink.common import Row
from pyflink.datastream.functions import (
    KeyedProcessFunction,
    ProcessFunction,
    RuntimeContext,
)
from sqlalchemy import create_engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.consumer_producer.action_taker.rules import RepeatCounter, Rules
from guardian_layer.consumer_producer.action_taker.schema import (
    AnomalyRecord as ActionTakerRecord,
)
from guardian_layer.consumer_producer.action_taker.schema import DlqRecord
from guardian_layer.consumer_producer.kafka_consumer.jobs.model_inference import (
    ERROR_CODE_TRITON_TIMEOUT,
    ERROR_CODE_TRITON_UNREACHABLE,
    INPUT_NAME,
    MODEL_INFER_METHOD,
    OUTCOME_ANOMALY,
    OUTCOME_DLQ,
    OUTPUT_NAME,
    SIGNAL_TRITON_TIMEOUT,
    SIGNAL_TRITON_UNREACHABLE,
    AsyncTritonGrpcClient,
    FeatureBatchWindow,
    ModelInferRequest,
    ModelInferResponse,
    RouteInferenceOutcome,
    ServedMeta,
    TritonAsyncInference,
    TritonAsyncProcessAdapter,
    TritonInferenceError,
    anomaly_scores,
    build_short_window_batch,
    decode_infer_response,
    encode_infer_request,
    load_model_meta,
    normalize_grpc_target,
    served_meta_path,
    threshold_for,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED
from guardian_layer.consumer_producer.kafka_consumer.shared.supabase_sink import (
    ERROR_CODE_SUPABASE_SINK,
    SIGNAL_SUPABASE_SINK_ERROR,
    SupabaseInferenceSink,
    normalize_database_url,
)
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.storage import ModelOutput, TransformedWindow, create_schema
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.schema import Anomalies, Metadata, Sensor


class FakeList:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, value: str) -> None:
        self.items.append(value)

    def get(self) -> list[str]:
        return list(self.items)

    def clear(self) -> None:
        self.items.clear()


class FakeValue:
    def __init__(self) -> None:
        self.current: int | None = None

    def value(self) -> int | None:
        return self.current

    def update(self, value: int) -> None:
        self.current = value

    def clear(self) -> None:
        self.current = None


class FakeRuntime:
    def get_list_state(self, descriptor: object) -> FakeList:
        return FakeList()

    def get_state(self, descriptor: object) -> FakeValue:
        return FakeValue()


class FakeContext:
    def __init__(self) -> None:
        self.now = 1_000
        self.timers: list[int] = []

    def timer_service(self) -> FakeContext:
        return self

    def current_processing_time(self) -> int:
        return self.now

    def register_processing_time_timer(self, timestamp: int) -> None:
        self.timers.append(timestamp)


def element_ctx(context: FakeContext) -> KeyedProcessFunction.Context:
    return cast(KeyedProcessFunction.Context, context)


def timer_ctx(context: FakeContext) -> KeyedProcessFunction.OnTimerContext:
    return cast(KeyedProcessFunction.OnTimerContext, context)


def make_reading(
    sensor_id: str,
    value: float,
    order: int,
    *,
    offset_seconds: float | None = None,
    cluster_id: str = "water_level",
) -> Sensor:
    step = float(order) if offset_seconds is None else offset_seconds
    base = datetime.now(UTC) - timedelta(seconds=60)
    return Sensor(
        sensor_id=sensor_id,
        cluster_id=cluster_id,
        value=value,
        unit="m",
        timestamp=base + timedelta(seconds=step),
        reading_id=f"r-{sensor_id}-{order}",
        metadata=Metadata(
            lat=36.8,
            lon=10.3,
            packet_order=order,
            type="water_level",
            lower_range=0.0,
            upper_range=12.0,
        ),
    )


def send_sensor(
    operator: FeatureBatchWindow, context: FakeContext, sensor: Sensor
) -> list[Row]:
    row = Row(
        sensor.cluster_id,
        sensor.sensor_id,
        sensor.reading_id,
        sensor.model_dump_json(),
    )
    return list(operator.process_element(row, element_ctx(context)))


def build_grpc_response(
    model_name: str,
    probs: np.ndarray,
    *,
    use_raw: bool = True,
    model_version: str = "1",
) -> Any:
    arr = np.ascontiguousarray(probs, dtype="<f4")
    resp = ModelInferResponse(model_name=model_name, model_version=model_version)
    out = resp.outputs.add()
    out.name = OUTPUT_NAME
    out.datatype = "FP32"
    out.shape.extend(int(d) for d in arr.shape)
    if use_raw:
        resp.raw_output_contents.append(arr.tobytes())
    else:
        out.contents.fp32_contents.extend(arr.ravel().tolist())
    return resp


def extract_request_matrix(request: Any) -> np.ndarray:
    assert len(request.inputs) == 1
    inp = request.inputs[0]
    assert inp.name == INPUT_NAME
    assert inp.datatype == "FP32"
    shape = tuple(int(d) for d in inp.shape)
    return np.frombuffer(request.raw_input_contents[0], dtype="<f4").reshape(shape)


class _TritonGenericHandler(grpc.GenericRpcHandler):
    def __init__(self, handler: Callable[[Any, grpc.aio.ServicerContext], Any]) -> None:
        self._rpc = grpc.unary_unary_rpc_method_handler(
            handler,
            request_deserializer=ModelInferRequest.FromString,
            response_serializer=ModelInferResponse.SerializeToString,
        )

    def service(self, handler_call_details: grpc.HandlerCallDetails) -> Any:
        if handler_call_details.method == MODEL_INFER_METHOD:
            return self._rpc
        return None


@asynccontextmanager
async def fake_triton_grpc_server(
    handler: Callable[[Any, grpc.aio.ServicerContext], Any],
):
    server = grpc.aio.server()
    server.add_generic_rpc_handlers((_TritonGenericHandler(handler),))
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        yield f"127.0.0.1:{port}"
    finally:
        await server.stop(grace=0)


def test_short_window_features_match_process_window():
    preprocessor = PreProcess()
    decompose = Decompose()
    meta = load_model_meta()

    rng = np.random.default_rng(7)
    readings = [
        *[
            make_reading("fast-1", 2.0 + float(rng.normal(0, 0.05)), i)
            for i in range(20)
        ],
        *[
            make_reading("fast-2", 4.0 + 0.02 * (i % 3), i, offset_seconds=i * 0.5)
            for i in range(20)
        ],
    ]

    full = process_window(preprocessor, decompose, preprocessor.method, readings)
    batch = build_short_window_batch(
        preprocessor, decompose, meta, readings, window_seconds=20.0, min_rate=0.5
    )

    assert batch.sensor_ids == ("fast-1", "fast-2")
    assert batch.sample_counts == (20.0, 20.0)
    assert batch.skipped_slow == 0
    assert batch.matrix.dtype == np.float32
    assert batch.matrix.shape == (2, len(meta.keys))

    expected = np.array(
        [[full[sid][key] for key in meta.keys] for sid in batch.sensor_ids],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(batch.matrix, expected)


def test_build_short_window_batch_filters_slow_sensors():
    preprocessor = PreProcess()
    decompose = Decompose()
    meta = load_model_meta()

    readings = [
        *[make_reading("fast-1", 3.0 + 0.01 * i, i) for i in range(12)],
        *[make_reading("slow-1", 3.0 + 0.01 * i, i) for i in range(3)],
    ]

    batch = build_short_window_batch(
        preprocessor, decompose, meta, readings, window_seconds=20.0, min_rate=0.5
    )

    assert batch.sensor_ids == ("fast-1",)
    assert batch.sample_counts == (12.0,)
    assert batch.skipped_slow == 1
    assert batch.matrix.shape == (1, len(meta.keys))


def _write_short_window_meta(tmp_path) -> Any:
    from guardian_layer.pipelines.denoise import cleaning_setup
    from guardian_layer.utils.config import get_settings

    settings = get_settings()
    prep = settings.preprocess
    keys = [*prep.counter_keys, *PreProcess().short_keys()]
    meta = {
        "method": prep.default_method,
        "threshold": 0.8853591307997704,
        "keys": keys,
        "classes": [c.value for c in settings.inference.classes],
        "rate_thresholds": {
            "1.0": 0.9419571571052074,
            "10.0": 0.8853591307997704,
        },
        "window_seconds": 20.0,
        "cleaning": cleaning_setup(prep.clean_method, prep.kalman),
    }
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_load_model_meta_and_threshold_match_baseline_model(tmp_path):
    root = find_project_root()
    assert root is not None
    shipped_dir = root / "models" / "short_window"
    if (shipped_dir / "meta.json").is_file():
        meta_path = shipped_dir / "meta.json"
        baseline = BaselineModel.load(shipped_dir)
    else:
        meta_path = _write_short_window_meta(tmp_path)
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        # Build a lightweight BaselineModel matching meta.json without shipped models/
        from xgboost import XGBClassifier

        rng = np.random.default_rng(0)
        x_train = rng.normal(size=(12, len(meta_doc["keys"]))).astype(np.float32)
        y_train = np.array([0, 1, 2] * 4, dtype=np.int64)
        clf = XGBClassifier(n_estimators=2, max_depth=2, eval_metric="mlogloss")
        clf.fit(x_train, y_train)
        clf.save_model(tmp_path / "model.json")
        baseline = BaselineModel.load(tmp_path)

    meta = load_model_meta(meta_path)

    assert meta.keys == baseline.keys
    assert meta.classes == baseline.classes
    assert meta.rate_thresholds == baseline.rate_thresholds

    for sample_count in (10.0, 20.0, 60.0, 150.0, 200.0):
        assert threshold_for(meta, sample_count) == pytest.approx(
            baseline.threshold_for(sample_count)
        )

    overridden = load_model_meta(meta_path, threshold_override=0.75)
    assert overridden.rate_thresholds == {}
    assert threshold_for(overridden, 20.0) == pytest.approx(0.75)


METADATA_MODULE = (
    "guardian_layer.consumer_producer.kafka_consumer.jobs.model_inference"
    ".helpers.metadata"
)


def _serve_from(monkeypatch: pytest.MonkeyPatch, repository: Path) -> None:
    """Point Flink's production Triton repository at `repository` (#194)."""
    settings = get_settings().model_copy(deep=True)
    settings.triton_deploy.environments["production"].repository_path = str(repository)
    monkeypatch.setattr(f"{METADATA_MODULE}.get_settings", lambda: settings)
    monkeypatch.delenv("MODEL_META_PATH", raising=False)


def test_served_meta_path_picks_the_highest_numeric_version(tmp_path: Path) -> None:
    # Triton loads the highest version folder; staging leftovers are not versions
    for name in ("2", "10", ".staging-ab12", "notes"):
        (tmp_path / name).mkdir()
    assert served_meta_path(tmp_path, "meta.json") == tmp_path / "10" / "meta.json"


def test_served_meta_path_is_none_when_nothing_is_deployed(tmp_path: Path) -> None:
    assert served_meta_path(tmp_path / "short_window", "meta.json") is None


def test_flink_reads_the_meta_of_the_served_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version_dir = tmp_path / "short_window" / "4"
    version_dir.mkdir(parents=True)
    _write_short_window_meta(version_dir)
    _serve_from(monkeypatch, tmp_path)
    meta = load_model_meta(model_name="short_window")
    assert meta.threshold == pytest.approx(0.8853591307997704)
    assert meta.rate_thresholds == {1.0: 0.9419571571052074, 10.0: 0.8853591307997704}


def test_served_version_without_meta_fails_instead_of_using_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "short_window" / "3").mkdir(parents=True)
    _serve_from(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="3"):
        load_model_meta(model_name="short_window")


def _serve_version(repository: Path, version: str, threshold: float) -> None:
    version_dir = repository / "short_window" / version
    version_dir.mkdir(parents=True)
    path = _write_short_window_meta(version_dir)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["threshold"] = threshold
    doc["rate_thresholds"] = {}  # so `threshold` decides
    path.write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def deployed_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The versions the fake Triton answers with, deployed on the volume."""
    for version in ("1", "3", "7"):
        _serve_version(tmp_path, version, 0.50)
    _serve_from(monkeypatch, tmp_path)


def test_served_meta_follows_a_deploy_without_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Triton loads a deployed version at once; Flink must switch thresholds too
    _serve_version(tmp_path, "4", 0.61)
    _serve_from(monkeypatch, tmp_path)
    served = ServedMeta(None, model_name="short_window")
    assert served.current().threshold == pytest.approx(0.61)
    _serve_version(tmp_path, "5", 0.72)
    assert served.current().threshold == pytest.approx(0.72)


def test_served_meta_returns_to_the_kept_version_after_a_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_version(tmp_path, "4", 0.61)
    _serve_version(tmp_path, "5", 0.72)
    _serve_from(monkeypatch, tmp_path)
    served = ServedMeta(None, model_name="short_window")
    assert served.current().threshold == pytest.approx(0.72)
    shutil.rmtree(tmp_path / "short_window" / "5")
    assert served.current().threshold == pytest.approx(0.61)


def test_served_meta_rereads_only_when_the_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_version(tmp_path, "4", 0.61)
    _serve_from(monkeypatch, tmp_path)
    served = ServedMeta(None, model_name="short_window")
    first = served.current()
    assert served.current() is first


def test_served_meta_keeps_an_explicit_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MODEL_META_PATH or meta_path pins the meta; deploys do not move it
    _serve_version(tmp_path, "4", 0.61)
    _serve_from(monkeypatch, tmp_path)
    pinned = tmp_path / "short_window" / "4" / "meta.json"
    served = ServedMeta(str(pinned), model_name="short_window")
    _serve_version(tmp_path, "5", 0.72)
    assert served.current().threshold == pytest.approx(0.61)


def _two_served_versions(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_version(repository, "4", 0.95)
    _serve_version(repository, "5", 0.50)
    _serve_from(monkeypatch, repository)


def test_for_version_reads_the_version_that_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # folder 5 is there, but Triton still answers with 4
    _two_served_versions(tmp_path, monkeypatch)
    served = ServedMeta(None, model_name="short_window")
    assert served.current().threshold == pytest.approx(0.50)
    answered = served.for_version("4")
    assert answered.threshold == pytest.approx(0.95)
    assert served.for_version("4") is answered
    assert served.for_version("5") is served.current()


def test_for_version_survives_a_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_from(monkeypatch, tmp_path)
    _serve_version(tmp_path, "4", 0.95)
    served = ServedMeta(None, model_name="short_window")
    _serve_version(tmp_path, "5", 0.50)  # deployed while the job runs
    assert served.for_version("5").threshold == pytest.approx(0.50)
    shutil.rmtree(tmp_path / "short_window" / "5")
    assert served.for_version("4").threshold == pytest.approx(0.95)
    # the rollback removes the folder first; Triton answers with 5 until its reload
    assert served.for_version("5").threshold == pytest.approx(0.50)


def test_for_version_keeps_the_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_served_versions(tmp_path, monkeypatch)
    pinned = tmp_path / "short_window" / "4" / "meta.json"
    monkeypatch.setenv("MODEL_META_PATH", str(pinned))
    served = ServedMeta(None, model_name="short_window")
    assert served.for_version("5").threshold == pytest.approx(0.95)


def test_for_version_without_a_served_version_uses_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_from(monkeypatch, tmp_path)
    nothing_deployed = ServedMeta(None, model_name="short_window")
    assert nothing_deployed.for_version("") is nothing_deployed.current()
    _serve_version(tmp_path, "4", 0.95)
    served = ServedMeta(None, model_name="short_window")
    assert served.for_version("") is served.current()


def test_for_version_never_guesses_for_a_version_that_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Triton answers with 1, but Flink's repository is empty or not mounted
    _serve_from(monkeypatch, tmp_path)
    served = ServedMeta(None, model_name="short_window")
    with pytest.raises(FileNotFoundError, match="1"):
        served.for_version("1")


def test_for_version_remembers_a_first_deploy_that_was_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_version(tmp_path, "1", 0.95)
    _serve_from(monkeypatch, tmp_path)
    served = ServedMeta(None, model_name="short_window")
    shutil.rmtree(tmp_path / "short_window")
    assert served.for_version("1").threshold == pytest.approx(0.95)


def test_for_version_uses_a_threshold_set_by_hand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MODEL_INFERENCE_THRESHOLD holds for every version, so no meta is needed
    _serve_from(monkeypatch, tmp_path)
    served = ServedMeta(None, model_name="short_window", threshold_override=0.8)
    assert served.for_version("1").threshold == pytest.approx(0.8)


def test_for_version_without_meta_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_served_versions(tmp_path, monkeypatch)
    served = ServedMeta(None, model_name="short_window")
    (tmp_path / "short_window" / "4" / "meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        served.for_version("4")


def test_protobuf_request_and_response_roundtrip():
    features = np.arange(40, dtype=np.float32).reshape(2, 20)
    req = encode_infer_request("short_window", features)
    wire = req.SerializeToString()
    parsed = ModelInferRequest.FromString(wire)
    assert parsed.model_name == "short_window"
    np.testing.assert_array_equal(extract_request_matrix(parsed), features)

    probs = np.array([[0.8, 0.15, 0.05], [0.1, 0.2, 0.7]], dtype=np.float32)
    for use_raw in (True, False):
        wire_resp = build_grpc_response(
            "short_window", probs, use_raw=use_raw
        ).SerializeToString()
        resp = ModelInferResponse.FromString(wire_resp)
        np.testing.assert_allclose(decode_infer_response("short_window", resp), probs)

    assert normalize_grpc_target("grpc://triton:8001/") == "triton:8001"
    assert normalize_grpc_target("triton:8001") == "triton:8001"


@pytest.mark.asyncio
async def test_async_grpc_client_roundtrip_and_concurrent_chunking():
    seen_shapes: list[tuple[int, ...]] = []

    async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
        assert request.model_name == "short_window"
        matrix = extract_request_matrix(request)
        seen_shapes.append(matrix.shape)
        # Echo row index encoded in probability to verify chunk reassembly order
        probs = np.zeros((len(matrix), 3), dtype=np.float32)
        probs[:, 0] = 0.2
        probs[:, 1] = matrix[:, 0]
        probs[:, 2] = 0.1
        return build_grpc_response("short_window", probs)

    async with fake_triton_grpc_server(handle) as target:
        client = AsyncTritonGrpcClient(target, timeout_s=5.0)
        try:
            features = np.arange(5 * 20, dtype=np.float32).reshape(5, 20)
            result = await client.infer("short_window", features, max_batch_size=2)
        finally:
            await client.aclose()

    assert sorted(seen_shapes) == [(1, 20), (2, 20), (2, 20)]
    assert result.shape == (5, 3)
    # Chunk order is preserved by asyncio.gather
    np.testing.assert_allclose(result[:, 1], features[:, 0])


@pytest.mark.asyncio
async def test_async_grpc_client_retries_unavailable_and_fails_fast_on_invalid_arg():
    attempts = 0
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    async def flaky(request: Any, context: grpc.aio.ServicerContext) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "triton warming up")
        matrix = extract_request_matrix(request)
        probs = np.tile(
            np.array([[0.9, 0.05, 0.05]], dtype=np.float32), (len(matrix), 1)
        )
        return build_grpc_response("short_window", probs)

    async with fake_triton_grpc_server(flaky) as target:
        client = AsyncTritonGrpcClient(
            target, retries=3, backoff_s=0.5, sleep=fake_sleep
        )
        try:
            out = await client.infer(
                "short_window", np.zeros((1, 20), dtype=np.float32), max_batch_size=16
            )
        finally:
            await client.aclose()

    assert attempts == 3
    assert delays == [0.5, 1.0]
    assert out.shape == (1, 3)

    bad_attempts = 0

    async def invalid_arg(request: Any, context: grpc.aio.ServicerContext) -> Any:
        nonlocal bad_attempts
        bad_attempts += 1
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "bad input shape")

    async with fake_triton_grpc_server(invalid_arg) as target:
        client = AsyncTritonGrpcClient(target, retries=3, sleep=fake_sleep)
        try:
            with pytest.raises(TritonInferenceError, match="bad input shape"):
                await client.infer(
                    "short_window",
                    np.zeros((1, 20), dtype=np.float32),
                    max_batch_size=16,
                )
        finally:
            await client.aclose()

    assert bad_attempts == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("deployed_versions")
async def test_two_stage_window_and_async_grpc_inference_end_to_end():
    calls: list[np.ndarray] = []

    async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
        matrix = extract_request_matrix(request)
        calls.append(matrix.copy())
        # ok-1: normal; bad-1: sensor_malfunction; bad-2: not_sensor_data
        probs = np.array(
            [
                [0.95, 0.03, 0.02],
                [0.01, 0.92, 0.07],
                [0.02, 0.03, 0.95],
            ],
            dtype=np.float32,
        )
        return build_grpc_response("short_window", probs)

    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    context = FakeContext()

    for i in range(15):
        send_sensor(window_op, context, make_reading("ok-1", 3.0 + 0.01 * i, i))
        send_sensor(window_op, context, make_reading("bad-1", 3.0, i))
        send_sensor(window_op, context, make_reading("bad-2", 3.0 + (i % 2), i))
    # Slow sensor (2 readings in 20 s) -> skipped
    for i in range(2):
        send_sensor(window_op, context, make_reading("slow-1", 3.0 + 0.1 * i, i))

    assert context.timers == [20_000]
    context.now = 20_000
    batch_rows = [
        r for r in window_op.on_timer(20_000, timer_ctx(context)) if isinstance(r, Row)
    ]
    assert len(batch_rows) == 1
    assert list(window_op._readings.get()) == []
    assert window_op._timer.value() is None

    async with fake_triton_grpc_server(handle) as target:
        async_op = TritonAsyncInference(
            triton_grpc_url=target, model_name="short_window", window_seconds=20
        )
        async_op.open(cast(RuntimeContext, FakeRuntime()))
        try:
            emitted = await async_op.async_invoke(batch_rows[0])
        finally:
            assert async_op._triton is not None
            await async_op._triton.aclose()

    assert len(calls) == 1
    assert calls[0].shape == (3, 20)
    anomaly_outcomes = [r for r in emitted if r[0] == OUTCOME_ANOMALY]
    assert len(anomaly_outcomes) == 2

    router = RouteInferenceOutcome()
    routed = [
        item
        for row in emitted
        for item in router.process_element(row, cast(ProcessFunction.Context, None))
    ]
    routed_anomalies = [item for item in routed if isinstance(item, Row)]
    records = [
        (
            cast(str, cast(Row, row)[0]),
            ActionTakerRecord.model_validate_json(cast(str, cast(Row, row)[1])),
        )
        for row in routed_anomalies
    ]
    assert [
        (key, rec.device_id, rec.label, rec.reading_id) for key, rec in records
    ] == [
        ("bad-1", "bad-1", Anomalies.SENSOR_MALFUNCTION, None),
        ("bad-2", "bad-2", Anomalies.NOT_SENSOR_DATA, None),
    ]


@pytest.mark.asyncio
async def test_rate_threshold_applied_per_sensor(tmp_path):
    # 1.0/s threshold = 0.941957..., 10.0/s threshold = 0.885359...
    # Score 0.90 (P(normal)=0.10) stays normal at 1/s, flagged at 10/s.
    meta_path = str(_write_short_window_meta(tmp_path))

    async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
        matrix = extract_request_matrix(request)
        probs = np.tile(
            np.array([[0.10, 0.85, 0.05]], dtype=np.float32), (len(matrix), 1)
        )
        return build_grpc_response("short_window", probs)

    window_op = FeatureBatchWindow(window_seconds=20, meta_path=meta_path)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    context = FakeContext()

    for i in range(20):
        send_sensor(window_op, context, make_reading("rate-1hz", 2.0 + 0.01 * i, i))
    for i in range(200):
        send_sensor(
            window_op,
            context,
            make_reading("rate-10hz", 2.0 + 0.001 * i, i, offset_seconds=i * 0.1),
        )

    batch_rows = list(window_op.on_timer(20_000, timer_ctx(context)))
    assert len(batch_rows) == 1

    async with fake_triton_grpc_server(handle) as target:
        async_op = TritonAsyncInference(
            triton_grpc_url=target, window_seconds=20, meta_path=meta_path
        )
        async_op.open(cast(RuntimeContext, FakeRuntime()))
        try:
            emitted = await async_op.async_invoke(batch_rows[0])
        finally:
            assert async_op._triton is not None
            await async_op._triton.aclose()

    anomaly_outcomes = [r for r in emitted if r[0] == OUTCOME_ANOMALY]
    assert len(anomaly_outcomes) == 1
    assert anomaly_outcomes[0][0] == OUTCOME_ANOMALY
    assert anomaly_outcomes[0][1] == "rate-10hz"
    parsed = ActionTakerRecord.model_validate_json(cast(str, anomaly_outcomes[0][2]))
    assert parsed.label is Anomalies.SENSOR_MALFUNCTION


@pytest.mark.asyncio
@pytest.mark.parametrize(("answered_by", "flagged"), [("4", 0), ("5", 1)])
async def test_scores_use_the_thresholds_of_the_version_that_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answered_by: str, flagged: int
) -> None:
    # score 0.90: normal for version 4 (0.95), an anomaly for version 5 (0.50)
    _two_served_versions(tmp_path, monkeypatch)

    async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
        probs = np.array([[0.10, 0.85, 0.05]], dtype=np.float32)
        return build_grpc_response("short_window", probs, model_version=answered_by)

    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    context = FakeContext()
    for i in range(20):
        send_sensor(window_op, context, make_reading("rate-1hz", 2.0 + 0.01 * i, i))
    batch_rows = list(window_op.on_timer(20_000, timer_ctx(context)))

    async with fake_triton_grpc_server(handle) as target:
        async_op = TritonAsyncInference(triton_grpc_url=target, window_seconds=20)
        async_op.open(cast(RuntimeContext, FakeRuntime()))
        try:
            emitted = await async_op.async_invoke(batch_rows[0])
        finally:
            assert async_op._triton is not None
            await async_op._triton.aclose()

    assert len([row for row in emitted if row[0] == OUTCOME_ANOMALY]) == flagged


@pytest.mark.asyncio
async def test_batch_from_a_version_without_meta_goes_to_the_dlq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a rollback removed folder 5 before this operator read it; Triton still answers 5
    _serve_version(tmp_path, "4", 0.95)
    _serve_from(monkeypatch, tmp_path)

    async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
        probs = np.array([[0.10, 0.85, 0.05]], dtype=np.float32)
        return build_grpc_response("short_window", probs, model_version="5")

    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    context = FakeContext()
    for i in range(20):
        send_sensor(window_op, context, make_reading("rate-1hz", 2.0 + 0.01 * i, i))
    batch_rows = list(window_op.on_timer(20_000, timer_ctx(context)))

    async with fake_triton_grpc_server(handle) as target:
        async_op = TritonAsyncInference(triton_grpc_url=target, window_seconds=20)
        async_op.open(cast(RuntimeContext, FakeRuntime()))
        try:
            emitted = await async_op.async_invoke(batch_rows[0])
        finally:
            assert async_op._triton is not None
            await async_op._triton.aclose()

    assert [row[0] for row in emitted] == [OUTCOME_DLQ]
    assert "version 5" in emitted[0][2]


@pytest.mark.asyncio
async def test_triton_unreachable_and_timeout_route_to_dlq_with_signal_reason_and_logs(
    caplog: pytest.LogCaptureFixture,
):
    async def always_unavailable(
        request: Any, context: grpc.aio.ServicerContext
    ) -> Any:
        await context.abort(grpc.StatusCode.UNAVAILABLE, "triton down")

    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    context = FakeContext()
    for i in range(12):
        send_sensor(window_op, context, make_reading("s1", 3.0 + 0.01 * i, i))
    batch_rows = list(window_op.on_timer(20_000, timer_ctx(context)))

    router = RouteInferenceOutcome()
    rules = Rules(RepeatCounter(threshold=5, window=timedelta(seconds=60)))

    with caplog.at_level(logging.ERROR):
        async with fake_triton_grpc_server(always_unavailable) as target:
            async_op = TritonAsyncInference(
                triton_grpc_url=target, retries=1, backoff_s=0.0
            )
            async_op.open(cast(RuntimeContext, FakeRuntime()))
            try:
                unreachable_out = await async_op.async_invoke(batch_rows[0])
                timeout_out = async_op.timeout(batch_rows[0])
            finally:
                assert async_op._triton is not None
                await async_op._triton.aclose()

    assert len(unreachable_out) == 1
    assert unreachable_out[0][0] == OUTCOME_DLQ
    ((tag, dlq_body),) = list(
        router.process_element(unreachable_out[0], cast(ProcessFunction.Context, None))
    )
    assert tag is REJECTED
    dlq_json = json.loads(cast(str, dlq_body))
    assert dlq_json["signal"] == SIGNAL_TRITON_UNREACHABLE
    assert dlq_json["error_code"] == ERROR_CODE_TRITON_UNREACHABLE
    assert "UNAVAILABLE" in dlq_json["reason"]
    assert "triton down" in dlq_json["reason"]
    assert dlq_json["raw"]["cluster_id"] == "water_level"
    assert dlq_json["raw"]["sensor_ids"] == ["s1"]

    # action_taker parses the DLQ record cleanly and takes no false device action
    parsed_dlq = DlqRecord.model_validate_json(cast(str, dlq_body))
    assert rules.decide(parsed_dlq) == []

    # Timeout also routes to DLQ with explicit signal and reason
    assert len(timeout_out) == 1
    assert timeout_out[0][0] == OUTCOME_DLQ
    timeout_json = json.loads(cast(str, timeout_out[0][2]))
    assert timeout_json["signal"] == SIGNAL_TRITON_TIMEOUT
    assert timeout_json["error_code"] == ERROR_CODE_TRITON_TIMEOUT
    assert "timed out" in timeout_json["reason"]

    # Explicit ERROR logs emitted with signal & reason context
    error_logs = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
    assert len(error_logs) >= 2
    assert any(
        getattr(rec, "signal", None) == SIGNAL_TRITON_UNREACHABLE
        and "triton down" in str(getattr(rec, "reason", ""))
        for rec in error_logs
    )
    assert any(
        getattr(rec, "signal", None) == SIGNAL_TRITON_TIMEOUT
        and "timed out" in str(getattr(rec, "reason", ""))
        for rec in error_logs
    )


def test_window_emits_nothing_when_only_slow_sensors():
    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    context = FakeContext()

    for i in range(3):
        send_sensor(window_op, context, make_reading("slow-only", 3.0, i))

    out = list(window_op.on_timer(20_000, timer_ctx(context)))
    assert [r for r in out if isinstance(r, Row)] == []
    assert list(window_op._readings.get()) == []
    assert window_op._timer.value() is None


@pytest.mark.usefixtures("deployed_versions")
def test_process_adapter_runs_async_grpc_on_flink_120_path():
    # Runs the Flink 1.20 fallback ProcessFunction adapter against a real gRPC server
    async def run_server_and_adapter() -> list[Row]:
        async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
            probs = np.array([[0.01, 0.95, 0.04]], dtype=np.float32)
            return build_grpc_response("short_window", probs)

        window_op = FeatureBatchWindow(window_seconds=20)
        window_op.open(cast(RuntimeContext, FakeRuntime()))
        ctx = FakeContext()
        for i in range(12):
            send_sensor(window_op, ctx, make_reading("s1", 3.0 + 0.01 * i, i))
        batch_row = list(window_op.on_timer(20_000, timer_ctx(ctx)))[0]

        async with fake_triton_grpc_server(handle) as target:
            adapter = TritonAsyncProcessAdapter(
                TritonAsyncInference(triton_grpc_url=target, window_seconds=20),
                timeout_s=5.0,
            )
            adapter.open(cast(RuntimeContext, FakeRuntime()))
            try:
                return await asyncio.to_thread(
                    lambda: list(
                        adapter.process_element(
                            batch_row, cast(ProcessFunction.Context, None)
                        )
                    )
                )
            finally:
                await asyncio.to_thread(adapter.close)

    emitted = asyncio.run(run_server_and_adapter())
    anomaly_outcomes = [r for r in emitted if r[0] == OUTCOME_ANOMALY]
    assert len(anomaly_outcomes) == 1
    assert anomaly_outcomes[0][0] == OUTCOME_ANOMALY
    assert anomaly_outcomes[0][1] == "s1"
    parsed = ActionTakerRecord.model_validate_json(cast(str, anomaly_outcomes[0][2]))
    assert parsed.label is Anomalies.SENSOR_MALFUNCTION


def test_anomaly_scores_rejects_invalid_shape():
    with pytest.raises(ValueError, match="2D probability matrix"):
        anomaly_scores(np.array([0.5, 0.5]))


def _memory_sqlite_engine():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    create_schema(engine)
    return engine


@pytest.mark.asyncio
@pytest.mark.usefixtures("deployed_versions")
async def test_supabase_sink_persists_transformed_windows_metadata_and_model_outputs():
    engine = _memory_sqlite_engine()

    async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
        probs = np.array(
            [
                [0.95, 0.03, 0.02],  # ok-1: normal (score 0.05)
                [0.01, 0.92, 0.07],  # bad-1: anomaly (score 0.99)
            ],
            dtype=np.float32,
        )
        return build_grpc_response("short_window", probs, model_version="7")

    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    ctx = FakeContext()
    for i in range(15):
        send_sensor(window_op, ctx, make_reading("ok-1", 3.0 + 0.01 * i, i))
        send_sensor(window_op, ctx, make_reading("bad-1", 3.0, i))
    batch_row = list(window_op.on_timer(20_000, timer_ctx(ctx)))[0]

    async with fake_triton_grpc_server(handle) as target:
        async_op = TritonAsyncInference(
            triton_grpc_url=target,
            model_name="short_window",
            mlflow_run_id="run-abc-123",
            window_seconds=20,
        )
        async_op._supabase = SupabaseInferenceSink(
            transform_engine=engine, inference_engine=engine
        )
        async_op.open(cast(RuntimeContext, FakeRuntime()))
        try:
            first_out = await async_op.async_invoke(batch_row)
            # Replay same batch (at-least-once recovery): must stay idempotent
            replay_out = await async_op.async_invoke(batch_row)
        finally:
            assert async_op._triton is not None
            await async_op._triton.aclose()

    first_anomalies = [r for r in first_out if r[0] == OUTCOME_ANOMALY]
    replay_anomalies = [r for r in replay_out if r[0] == OUTCOME_ANOMALY]
    assert len(first_anomalies) == 1
    assert len(replay_anomalies) == 1
    assert first_anomalies[0][0] == OUTCOME_ANOMALY
    assert first_anomalies[0][1] == "bad-1"

    with Session(engine) as session:
        windows = session.scalars(
            select(TransformedWindow).order_by(TransformedWindow.sensor_id)
        ).all()
        outputs = session.scalars(
            select(ModelOutput).order_by(ModelOutput.sensor_id)
        ).all()

    assert [w.sensor_id for w in windows] == ["bad-1", "ok-1"]
    meta_keys = set(load_model_meta().keys)
    for w in windows:
        assert meta_keys <= set(w.features.keys())
        assert w.features["sample_count"] == 15.0
        md = w.features["metadata"]
        assert md["cluster_id"] == "water_level"
        assert md["unit"] == "m"
        assert md["sensor_type"] == "water_level"
        assert md["lat"] == pytest.approx(36.8)
        assert md["lon"] == pytest.approx(10.3)
        assert md["lower_range"] == 0.0
        assert md["upper_range"] == 12.0
        assert md["sample_count"] == 15
        assert md["last_reading_id"] == f"r-{w.sensor_id}-14"

    by_sensor_id = {w.sensor_id: w.id for w in windows}
    assert len(outputs) == 2
    bad_out, ok_out = outputs
    assert bad_out.sensor_id == "bad-1"
    assert bad_out.transformed_window_id == by_sensor_id["bad-1"]
    assert bad_out.is_anomaly is True
    assert bad_out.score == pytest.approx(0.99, abs=1e-4)
    assert bad_out.model_name == "short_window"
    assert bad_out.model_version == "7"
    assert bad_out.mlflow_run_id == "run-abc-123"

    assert ok_out.sensor_id == "ok-1"
    assert ok_out.transformed_window_id == by_sensor_id["ok-1"]
    assert ok_out.is_anomaly is False
    assert ok_out.score == pytest.approx(0.05, abs=1e-4)
    assert ok_out.model_version == "7"


@pytest.mark.asyncio
async def test_triton_outage_still_persists_transformed_window_and_routes_dlq():
    engine = _memory_sqlite_engine()

    async def always_unavailable(
        request: Any, context: grpc.aio.ServicerContext
    ) -> Any:
        await context.abort(grpc.StatusCode.UNAVAILABLE, "triton down")

    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    ctx = FakeContext()
    for i in range(12):
        send_sensor(window_op, ctx, make_reading("s1", 3.0 + 0.01 * i, i))
    batch_row = list(window_op.on_timer(20_000, timer_ctx(ctx)))[0]

    async with fake_triton_grpc_server(always_unavailable) as target:
        async_op = TritonAsyncInference(
            triton_grpc_url=target, retries=0, backoff_s=0.0
        )
        async_op._supabase = SupabaseInferenceSink(
            transform_engine=engine, inference_engine=engine
        )
        async_op.open(cast(RuntimeContext, FakeRuntime()))
        try:
            out = await async_op.async_invoke(batch_row)
        finally:
            assert async_op._triton is not None
            await async_op._triton.aclose()

    assert len(out) == 1
    assert out[0][0] == OUTCOME_DLQ
    assert json.loads(cast(str, out[0][2]))["signal"] == SIGNAL_TRITON_UNREACHABLE

    with Session(engine) as session:
        assert len(session.scalars(select(TransformedWindow)).all()) == 1
        assert len(session.scalars(select(ModelOutput)).all()) == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("deployed_versions")
async def test_supabase_failure_routes_dlq_without_blocking_anomalies(
    caplog: pytest.LogCaptureFixture,
):
    broken_engine = _memory_sqlite_engine()

    async def handle(request: Any, context: grpc.aio.ServicerContext) -> Any:
        probs = np.array([[0.01, 0.95, 0.04]], dtype=np.float32)
        return build_grpc_response("short_window", probs, model_version="3")

    window_op = FeatureBatchWindow(window_seconds=20)
    window_op.open(cast(RuntimeContext, FakeRuntime()))
    ctx = FakeContext()
    for i in range(12):
        send_sensor(window_op, ctx, make_reading("s1", 3.0 + 0.01 * i, i))
    batch_row = list(window_op.on_timer(20_000, timer_ctx(ctx)))[0]

    sink = SupabaseInferenceSink(
        transform_engine=broken_engine,
        inference_engine=broken_engine,
        retries=1,
        backoff_s=0.0,
        sleep=lambda _: None,
    )

    def broken_begin():
        raise OperationalError("INSERT", {}, Exception("supabase unreachable"))

    broken_engine.begin = broken_begin  # type: ignore[method-assign]

    with caplog.at_level(logging.ERROR):
        async with fake_triton_grpc_server(handle) as target:
            async_op = TritonAsyncInference(triton_grpc_url=target)
            async_op._supabase = sink
            async_op.open(cast(RuntimeContext, FakeRuntime()))
            try:
                out = await async_op.async_invoke(batch_row)
            finally:
                assert async_op._triton is not None
                await async_op._triton.aclose()

    dlq_rows = [row for row in out if row[0] == OUTCOME_DLQ]
    anomaly_rows = [row for row in out if row[0] == OUTCOME_ANOMALY]

    assert len(anomaly_rows) == 1
    assert anomaly_rows[0][1] == "s1"
    assert len(dlq_rows) == 1
    dlq_payload = json.loads(cast(str, dlq_rows[0][2]))
    assert dlq_payload["signal"] == SIGNAL_SUPABASE_SINK_ERROR
    assert dlq_payload["error_code"] == ERROR_CODE_SUPABASE_SINK
    assert "supabase unreachable" in dlq_payload["reason"]
    assert DlqRecord.model_validate_json(cast(str, dlq_rows[0][2])).error_code == (
        ERROR_CODE_SUPABASE_SINK
    )


def test_normalize_database_url_uses_psycopg3():
    assert normalize_database_url("postgresql://u:p@host:6543/postgres") == (
        "postgresql+psycopg://u:p@host:6543/postgres"
    )
    assert normalize_database_url("postgres://u:p@host:5432/postgres") == (
        "postgresql+psycopg://u:p@host:5432/postgres"
    )
    assert normalize_database_url("postgresql+psycopg://u:p@host/db") == (
        "postgresql+psycopg://u:p@host/db"
    )


def test_infra_wiring_for_model_inference_job():
    root = find_project_root()
    assert root is not None

    kafka_init = (root / "infra" / "kafka" / "kafka-init.sh").read_text(
        encoding="utf-8"
    )
    expected_acl_loop = (
        "for topic in telemetry-ingest telemetry-validated model-verification;"
    )
    assert expected_acl_loop in kafka_init

    compose = yaml.safe_load(
        (root / "compose/services/compose.processing.yml").read_text(encoding="utf-8")
    )
    submitter = compose["services"]["model-inference-submitter"]
    assert "model_inference_job.py" in submitter["command"]
    assert (
        submitter["environment"]["TRITON_GRPC_URL"] == "${TRITON_GRPC_URL:-triton:8001}"
    )

    enrich = (root / "infra" / "fluent-bit" / "enrich.lua").read_text(encoding="utf-8")
    assert '{ "^model%-inference%-submitter$", "flink" }' in enrich


def _build_reference_kserve_pb2():
    """Build official KServe v2 ModelInferRequest/Response via host google.protobuf."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "golden_kserve_grpc_service.proto"
    fdp.package = "inference"
    fdp.syntax = "proto3"

    f_str = descriptor_pb2.FieldDescriptorProto.TYPE_STRING
    f_int64 = descriptor_pb2.FieldDescriptorProto.TYPE_INT64
    f_bytes = descriptor_pb2.FieldDescriptorProto.TYPE_BYTES
    f_float = descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT
    f_msg = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE

    def add_field(msg, name, number, ftype, *, repeated=False, type_name=None):
        f = msg.field.add()
        f.name = name
        f.number = number
        f.type = ftype
        f.label = (
            descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
            if repeated
            else descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
        )
        if type_name is not None:
            f.type_name = type_name

    # InferParameter (simplified with string_param = 3) for unknown-field skip tests
    param = fdp.message_type.add()
    param.name = "InferParameter"
    add_field(param, "string_param", 3, f_str)

    contents = fdp.message_type.add()
    contents.name = "InferTensorContents"
    add_field(contents, "fp32_contents", 6, f_float, repeated=True)

    req = fdp.message_type.add()
    req.name = "ModelInferRequest"
    in_t = req.nested_type.add()
    in_t.name = "InferInputTensor"
    add_field(in_t, "name", 1, f_str)
    add_field(in_t, "datatype", 2, f_str)
    add_field(in_t, "shape", 3, f_int64, repeated=True)
    req_out = req.nested_type.add()
    req_out.name = "InferRequestedOutputTensor"
    add_field(req_out, "name", 1, f_str)
    add_field(req, "model_name", 1, f_str)
    add_field(req, "model_version", 2, f_str)
    add_field(req, "id", 3, f_str)
    add_field(
        req,
        "inputs",
        5,
        f_msg,
        repeated=True,
        type_name=".inference.ModelInferRequest.InferInputTensor",
    )
    add_field(
        req,
        "outputs",
        6,
        f_msg,
        repeated=True,
        type_name=".inference.ModelInferRequest.InferRequestedOutputTensor",
    )
    add_field(req, "raw_input_contents", 7, f_bytes, repeated=True)

    resp = fdp.message_type.add()
    resp.name = "ModelInferResponse"
    param_entry = resp.nested_type.add()
    param_entry.name = "ParametersEntry"
    param_entry.options.map_entry = True
    add_field(param_entry, "key", 1, f_str)
    add_field(param_entry, "value", 2, f_msg, type_name=".inference.InferParameter")
    out_t = resp.nested_type.add()
    out_t.name = "InferOutputTensor"
    add_field(out_t, "name", 1, f_str)
    add_field(out_t, "datatype", 2, f_str)
    add_field(out_t, "shape", 3, f_int64, repeated=True)
    add_field(out_t, "contents", 5, f_msg, type_name=".inference.InferTensorContents")
    add_field(resp, "model_name", 1, f_str)
    add_field(resp, "model_version", 2, f_str)
    add_field(resp, "id", 3, f_str)
    add_field(
        resp,
        "parameters",
        4,
        f_msg,
        repeated=True,
        type_name=".inference.ModelInferResponse.ParametersEntry",
    )
    add_field(
        resp,
        "outputs",
        5,
        f_msg,
        repeated=True,
        type_name=".inference.ModelInferResponse.InferOutputTensor",
    )
    add_field(resp, "raw_output_contents", 6, f_bytes, repeated=True)

    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    classes = message_factory.GetMessageClassesForFiles([fdp.name], pool)
    return (
        pool,
        classes["inference.ModelInferRequest"],
        classes["inference.ModelInferResponse"],
    )


def test_golden_wire_compatibility_with_google_protobuf():
    """Prove pure-Python proto codec is wire-compatible with standard protobuf."""
    _pool, pb_req_cls, pb_resp_cls = _build_reference_kserve_pb2()

    features = np.arange(40, dtype=np.float32).reshape(2, 20)
    wire_req = encode_infer_request(
        "short_window", features, model_version="3"
    ).SerializeToString()

    # Parse our pure-Python wire bytes using official google.protobuf
    parsed_req = pb_req_cls.FromString(wire_req)
    assert parsed_req.model_name == "short_window"
    assert parsed_req.model_version == "3"
    assert len(parsed_req.inputs) == 1
    assert parsed_req.inputs[0].name == INPUT_NAME
    assert parsed_req.inputs[0].datatype == "FP32"
    assert list(parsed_req.inputs[0].shape) == [2, 20]
    assert len(parsed_req.outputs) == 1
    assert parsed_req.outputs[0].name == OUTPUT_NAME
    assert len(parsed_req.raw_input_contents) == 1
    decoded_features = np.frombuffer(
        parsed_req.raw_input_contents[0], dtype="<f4"
    ).reshape(2, 20)
    np.testing.assert_array_equal(decoded_features, features)

    # Reverse direction: encode with official google.protobuf (both raw and typed
    # contents, plus unknown field 4 parameters), decode with our pure-Python codec
    probs = np.array([[0.85, 0.10, 0.05], [0.05, 0.25, 0.70]], dtype=np.float32)
    for use_raw in (True, False):
        pb_resp = pb_resp_cls(model_name="short_window", model_version="3", id="req-1")
        pb_resp.parameters["sequence_id"].string_param = "seq-42"
        out = pb_resp.outputs.add()
        out.name = OUTPUT_NAME
        out.datatype = "FP32"
        out.shape.extend([2, 3])
        if use_raw:
            pb_resp.raw_output_contents.append(
                np.ascontiguousarray(probs, dtype="<f4").tobytes()
            )
        else:
            out.contents.fp32_contents.extend(probs.ravel().tolist())

        wire_resp = pb_resp.SerializeToString()
        parsed_resp = ModelInferResponse.FromString(wire_resp)
        assert parsed_resp.model_name == "short_window"
        assert parsed_resp.model_version == "3"
        assert parsed_resp.id == "req-1"
        np.testing.assert_allclose(
            decode_infer_response("short_window", parsed_resp), probs
        )


def test_golden_wire_compatibility_with_tritonclient_if_installed():
    """Cross-check wire bytes directly against tritonclient.grpc.service_pb2."""
    service_pb2 = pytest.importorskip("tritonclient.grpc.service_pb2")

    features = np.arange(40, dtype=np.float32).reshape(2, 20)
    wire_req = encode_infer_request(
        "short_window", features, model_version="2"
    ).SerializeToString()

    tc_req = service_pb2.ModelInferRequest.FromString(wire_req)
    assert tc_req.model_name == "short_window"
    assert tc_req.model_version == "2"
    assert tc_req.inputs[0].name == INPUT_NAME
    assert tc_req.inputs[0].datatype == "FP32"
    assert list(tc_req.inputs[0].shape) == [2, 20]
    assert tc_req.outputs[0].name == OUTPUT_NAME
    np.testing.assert_array_equal(
        np.frombuffer(tc_req.raw_input_contents[0], dtype="<f4").reshape(2, 20),
        features,
    )

    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=np.float32)
    for use_raw in (True, False):
        tc_resp = service_pb2.ModelInferResponse(
            model_name="short_window", model_version="2"
        )
        out = tc_resp.outputs.add()
        out.name = OUTPUT_NAME
        out.datatype = "FP32"
        out.shape.extend([2, 3])
        if use_raw:
            tc_resp.raw_output_contents.append(
                np.ascontiguousarray(probs, dtype="<f4").tobytes()
            )
        else:
            out.contents.fp32_contents.extend(probs.ravel().tolist())
        parsed = ModelInferResponse.FromString(tc_resp.SerializeToString())
        assert parsed.model_version == "2"
        np.testing.assert_allclose(decode_infer_response("short_window", parsed), probs)


def test_local_postgres_url_from_env_uses_secret_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    from guardian_layer.consumer_producer.kafka_consumer.shared.supabase_sink import (
        _local_postgres_url_from_env,
    )

    pw_file = tmp_path / "postgres_password.txt"
    pw_file.write_text("p@ss/word\n", encoding="utf-8")
    monkeypatch.setenv("POSTGRES_HOST", "postgres")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_USER", "guardian")
    monkeypatch.setenv("POSTGRES_DB", "guardian")
    monkeypatch.setenv("POSTGRES_PASSWORD_FILE", str(pw_file))

    assert _local_postgres_url_from_env() == (
        "postgresql+psycopg://guardian:p%40ss%2Fword@postgres:5432/guardian"
    )


def test_prewindowed_batch_bypasses_second_window_via_direct_feature_batch():
    from guardian_layer.consumer_producer.kafka_consumer.jobs.model_inference import (
        PREWINDOWED_BATCH,
        DirectFeatureBatch,
        ParseVerificationInput,
        decode_batch_row,
    )
    from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
        StaticCheckWindow,
    )

    class _FakeList:
        def __init__(self) -> None:
            self.items: list[str] = []

        def add(self, value: str) -> None:
            self.items.append(value)

        def get(self) -> list[str]:
            return list(self.items)

        def clear(self) -> None:
            self.items.clear()

    class _FakeMap(dict[str, int]):
        def contains(self, key: str) -> bool:
            return key in self

        def put(self, key: str, value: int) -> None:
            self[key] = value

    class _FakeValue:
        def __init__(self) -> None:
            self.current: int | None = None

        def value(self) -> int | None:
            return self.current

        def update(self, value: int) -> None:
            self.current = value

        def clear(self) -> None:
            self.current = None

    class _FakeRuntime:
        def get_list_state(self, _d: object) -> _FakeList:
            return _FakeList()

        def get_map_state(self, _d: object) -> _FakeMap:
            return _FakeMap()

        def get_state(self, _d: object) -> _FakeValue:
            return _FakeValue()

    class _FakeCtx:
        def __init__(self) -> None:
            self.now = 1_000

        def timer_service(self):
            return self

        def current_processing_time(self) -> int:
            return self.now

        def register_processing_time_timer(self, _ts: int) -> None:
            pass

    sc = StaticCheckWindow(window_seconds=20, slide_seconds=5, emit_window_batches=True)
    sc.open(cast(RuntimeContext, _FakeRuntime()))
    ctx = _FakeCtx()

    for order in range(25):
        s = make_reading("s1", 3.0 + 0.01 * order, order=order)
        list(
            sc.process_element(
                Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
                cast(Any, ctx),
            )
        )

    ctx.now = 5_000
    emitted = [
        item for item in sc.on_timer(5_000, cast(Any, ctx)) if isinstance(item, Row)
    ]
    assert len(emitted) == 1
    envelope_json = cast(str, emitted[0][1])

    # ParseVerificationInput routes window_batch_v1 to PREWINDOWED_BATCH
    parsed = list(
        ParseVerificationInput().process_element(envelope_json, cast(Any, None))
    )
    assert len(parsed) == 1
    tag, payload = parsed[0]
    assert tag is PREWINDOWED_BATCH

    # DirectFeatureBatch immediately emits BATCH_RECORD_TYPE with zero timer wait
    direct = DirectFeatureBatch(window_seconds=20)
    direct.open(cast(RuntimeContext, _FakeRuntime()))
    rows = list(direct.process_element(payload, cast(Any, None)))
    assert len(rows) == 1
    cluster_id, w_start, w_end, sensor_ids, sample_counts, _meta, matrix = (
        decode_batch_row(rows[0], len(load_model_meta().keys))
    )
    assert cluster_id == "water_level"
    assert (w_end - w_start).total_seconds() == pytest.approx(20.0)
    assert sensor_ids == ("s1",)
    assert sample_counts == (25.0,)
    assert matrix.shape == (1, len(load_model_meta().keys))


def test_sliding_feature_batch_window_retains_trailing_20s_and_skips_idle():
    from guardian_layer.consumer_producer.kafka_consumer.jobs.model_inference import (
        decode_batch_row,
    )

    win = FeatureBatchWindow(window_seconds=20, slide_seconds=5)
    runtime = FakeRuntime()
    win.open(cast(RuntimeContext, runtime))
    ctx = FakeContext()

    ctx.now = 1_000
    for order in range(25):
        s = make_reading("s1", 3.0 + 0.01 * order, order=order)
        win.process_element(
            Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
            cast(Any, ctx),
        )
    assert ctx.timers == [5_000]

    # Slide 1 at 5s: emits batch
    ctx.now = 5_000
    out1 = list(win.on_timer(5_000, cast(Any, ctx)))
    assert len(out1) == 1

    # Slide 2 at 10s (idle): emits nothing
    ctx.now = 10_000
    out2 = list(win.on_timer(10_000, cast(Any, ctx)))
    assert out2 == []

    # Slide 3 at 15s (1 new reading): trailing 20s has 26 readings
    ctx.now = 12_000
    s_new = make_reading("s1", 3.5, order=25)
    win.process_element(
        Row(
            s_new.cluster_id,
            s_new.sensor_id,
            s_new.reading_id,
            s_new.model_dump_json(),
        ),
        cast(Any, ctx),
    )
    ctx.now = 15_000
    out3 = list(win.on_timer(15_000, cast(Any, ctx)))
    assert len(out3) == 1
    _, _, _, _, sample_counts, _, _ = decode_batch_row(
        out3[0], len(load_model_meta().keys)
    )
    assert sample_counts == (26.0,)


def test_compressed_prewindowed_batch_roundtrips_through_direct_feature_batch():
    from guardian_layer.consumer_producer.kafka_consumer.jobs.model_inference import (
        PREWINDOWED_BATCH,
        DirectFeatureBatch,
        ParseVerificationInput,
        decode_batch_row,
    )
    from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check.operators.window import (  # noqa: E501
        _encode_window_batch,
    )

    raws = [
        make_reading("s1", 3.0 + 0.01 * i, order=i).model_dump_json() for i in range(25)
    ]
    w_end = datetime(2026, 12, 10, 15, 0, 20, tzinfo=UTC)
    w_start = w_end - timedelta(seconds=20)
    envelope = _encode_window_batch(
        "water_level", w_start, w_end, 20, raws, compress_threshold=0
    )
    parsed_json = json.loads(envelope)
    assert "readings_gz_b64" in parsed_json
    assert "readings" not in parsed_json

    routed = list(ParseVerificationInput().process_element(envelope, cast(Any, None)))
    assert len(routed) == 1
    tag, payload = routed[0]
    assert tag is PREWINDOWED_BATCH

    direct = DirectFeatureBatch(window_seconds=20)
    direct.open(cast(RuntimeContext, FakeRuntime()))
    rows = list(direct.process_element(payload, cast(Any, None)))
    assert len(rows) == 1
    cluster_id, _, _, sensor_ids, sample_counts, _, _ = decode_batch_row(
        rows[0], len(load_model_meta().keys)
    )
    assert cluster_id == "water_level"
    assert sensor_ids == ("s1",)
    assert sample_counts == (25.0,)

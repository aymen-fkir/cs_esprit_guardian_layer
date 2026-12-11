"""End-to-end tests for processed_readings DB sink, reading_id preservation,
1-per-reading telemetry-confirmation verdicts, and prod Twin-JWE encryption."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pyflink.common import Row
from pyflink.datastream.functions import ProcessFunction, RuntimeContext
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from guardian_layer.ai.dataset_builder.pipeline.reader import ReadingSource
from guardian_layer.consumer_producer.kafka_consumer.jobs.model_inference import (
    DirectFeatureBatch,
    RouteInferenceOutcome,
    TritonAsyncInference,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation import (
    PersistProcessedReadings,
    VaultJweKeyRing,
    shard_for_sensor_json,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    StaticCheckWindow,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.confirmation import (
    CONFIRMATION,
    EncryptKeyedJwe,
    VerdictSigner,
    build_confirmation_verdict,
    verify_confirmation_verdict,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.supabase_sink import (
    SupabaseProcessedSink,
)
from guardian_layer.data_transformer.transformer.twin_v1 import TwinToGuardian
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.storage import ProcessedReading, create_schema
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.schema import Metadata, Sensor


class _FakeList:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, value: str) -> None:
        self.items.append(value)

    def get(self) -> list[str]:
        return list(self.items)

    def clear(self) -> None:
        self.items.clear()


class _FakeMap(dict[Any, Any]):
    def contains(self, key: Any) -> bool:
        return key in self

    def put(self, key: Any, value: Any) -> None:
        self[key] = value

    def remove(self, key: Any) -> None:
        self.pop(key, None)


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
    def __init__(self, now: int = 1_000) -> None:
        self.now = now
        self.timers: list[int] = []
        self.deleted_timers: list[int] = []

    def timer_service(self) -> _FakeCtx:
        return self

    def current_processing_time(self) -> int:
        return self.now

    def register_processing_time_timer(self, ts: int) -> None:
        self.timers.append(ts)

    def delete_processing_time_timer(self, ts: int) -> None:
        self.deleted_timers.append(ts)


def _sensor(
    sensor_id: str,
    value: float,
    order: int,
    *,
    reading_id: str | None = None,
    ts_offset_s: float = 0.0,
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id="water_level",
        value=value,
        unit="m",
        timestamp=datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
        + timedelta(seconds=ts_offset_s or order * 0.5),
        reading_id=reading_id if reading_id is not None else f"r-{sensor_id}-{order}",
        metadata=Metadata(
            lat=36.8,
            lon=10.3,
            packet_order=order,
            type="water_level",
            lower_range=0.0,
            upper_range=12.0,
        ),
    )


def _write_test_meta(tmp_path: Path) -> Path:
    pp = PreProcess()
    keys = [*pp.settings.counter_keys, *pp.short_keys()]
    prep = get_settings().preprocess
    cleaning: dict[str, Any] = {"clean_method": prep.clean_method}
    if prep.clean_method == "kalman":
        cleaning["kalman"] = prep.kalman.model_dump()
    meta = {
        "method": "none",
        "threshold": 0.5,
        "keys": keys,
        "classes": ["sensor_malfunction", "not_sensor_data"],
        "rate_thresholds": {"1.0": 0.5},
        "window_seconds": 20.0,
        "cleaning": cleaning,
    }
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_processed_reading_decoupled_from_raw_and_preserves_reading_id() -> None:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    create_schema(engine)

    cols = {c["name"] for c in inspect(engine).get_columns("processed_readings")}
    assert "raw_reading_id" not in cols
    assert "reading_id" in cols
    assert inspect(engine).get_foreign_keys("processed_readings") == []

    # Transform inbound Twin payload and verify reading_id is never altered
    twin_payload = {
        "device_id": "z1-wl1",
        "device_type": "water_level",
        "reading_id": "twin-exact-id-98765",
        "value": 3.4,
        "unit": "meters",
        "ts": "2026-12-10T12:00:00Z",
        "seq": 42,
        "location": {"lat": 36.8, "lon": 10.2},
        "lower_range": 0.0,
        "upper_range": 12.0,
    }
    transformed = TwinToGuardian().transform(twin_payload)
    assert transformed.reading_id == "twin-exact-id-98765"

    sink = SupabaseProcessedSink(engine=engine)
    op = PersistProcessedReadings(batch_size=2, flush_interval_ms=500, sink=sink)
    op.open(cast(RuntimeContext, _FakeRuntime()))
    ctx = _FakeCtx(now=1_000)

    # First record buffers and arms a timer
    assert list(op.process_element(transformed.model_dump_json(), cast(Any, ctx))) == []
    assert ctx.timers == [1_500]

    # Duplicate reading_id triggers batch flush (size=2); conflict keeps 1 row
    assert list(op.process_element(transformed.model_dump_json(), cast(Any, ctx))) == []

    # Trailing single record flushes via timer
    second = _sensor("z1-wl1", 3.5, 43, reading_id="twin-exact-id-98766")
    assert list(op.process_element(second.model_dump_json(), cast(Any, ctx))) == []
    assert list(op.on_timer(1_500, cast(Any, ctx))) == []

    with Session(engine) as session:
        rows = session.scalars(
            select(ProcessedReading).order_by(ProcessedReading.id)
        ).all()
    assert [r.reading_id for r in rows] == [
        "twin-exact-id-98765",
        "twin-exact-id-98766",
    ]
    assert rows[0].sensor_metadata is not None
    assert rows[0].sensor_metadata["packet_order"] == 42

    # ReadingSource also preserves reading_id when reading back
    fetched = ReadingSource().fetch(
        engine, start=None, end=datetime(2026, 12, 11, tzinfo=UTC)
    )
    assert [s.reading_id for s in fetched] == [
        "twin-exact-id-98765",
        "twin-exact-id-98766",
    ]
    assert ctx.deleted_timers == [1_500]


def test_shard_for_sensor_json_is_deterministic_and_bounded() -> None:
    s1 = _sensor("WX-G.1", 25.0, 1).model_dump_json()
    s1_other_val = _sensor("WX-G.1", 29.5, 2).model_dump_json()
    assert shard_for_sensor_json(s1, 12) == shard_for_sensor_json(s1_other_val, 12)

    shards = {
        shard_for_sensor_json(_sensor(f"sensor-{i}", 1.0, i).model_dump_json(), 12)
        for i in range(100)
    }
    assert shards <= {str(i) for i in range(12)}
    assert len(shards) > 1


def test_processed_sink_switches_between_local_postgres_and_supabase_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def fake_builder(url: str) -> Any:
        captured.append(url)
        return create_engine("sqlite+pysqlite:///:memory:")

    monkeypatch.setattr(
        "guardian_layer.consumer_producer.kafka_consumer.shared.supabase_sink."
        "build_supabase_engine",
        fake_builder,
    )

    # 1. Explicit Supabase URL
    monkeypatch.setenv(
        "PROCESSED_DATABASE_URL",
        "postgresql://processed_writer:pw@aws-0-eu.pooler.supabase.com:6543/postgres",
    )
    s1 = SupabaseProcessedSink()
    assert s1.enabled
    assert "supabase.com:6543" in captured[-1]
    s1.close()

    # 2. Explicit local Postgres URL via GUARDIAN_DATABASE_URL
    monkeypatch.delenv("PROCESSED_DATABASE_URL", raising=False)
    monkeypatch.setenv(
        "GUARDIAN_DATABASE_URL",
        "postgresql://guardian:pw@postgres:5432/guardian",
    )
    s2 = SupabaseProcessedSink()
    assert s2.enabled
    assert captured[-1] == "postgresql://guardian:pw@postgres:5432/guardian"
    s2.close()


def test_static_check_emits_untrusted_only_for_flagged_and_deduplicates() -> None:
    op = StaticCheckWindow(window_seconds=20, slide_seconds=5, emit_window_batches=True)
    op.open(cast(RuntimeContext, _FakeRuntime()))
    ctx = _FakeCtx(now=1_000)

    # Slide 1: 5 clean sensors + 1 out-of-range sensor ("bad")
    for idx in range(5):
        s = _sensor(f"ok-{idx}", 3.0, order=1, reading_id=f"r-ok-{idx}-s1")
        list(
            op.process_element(
                Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
                cast(Any, ctx),
            )
        )
    bad1 = _sensor("bad", 12.5, order=1, reading_id="r-bad-s1")
    bad_row = Row(
        bad1.cluster_id, bad1.sensor_id, bad1.reading_id, bad1.model_dump_json()
    )
    list(op.process_element(bad_row, cast(Any, ctx)))

    ctx.now = 5_000
    out1 = list(op.on_timer(5_000, cast(Any, ctx)))
    confs1 = [
        json.loads(cast(str, item[1][1]))
        for item in out1
        if isinstance(item, tuple) and item[0] is CONFIRMATION
    ]
    batches1 = [
        json.loads(cast(str, item[1])) for item in out1 if isinstance(item, Row)
    ]

    # Only flagged readings emit from static-check; clean ones pass to verification
    assert len(confs1) == 1
    assert confs1[0]["reading_id"] == "r-bad-s1"
    assert confs1[0]["device_id"] == "bad"
    assert confs1[0]["state"] == "UNTRUSTED"
    assert confs1[0]["trusted"] is False
    assert confs1[0]["trust"] == 0.02
    assert "out_of_range" in confs1[0]["reasons"]
    assert re.fullmatch(r"v-[0-9a-f]{6}", confs1[0]["verdict_id"])
    assert len(confs1[0]["sig_hash"]) == 16
    assert (
        hashlib.sha256(confs1[0]["sig"].encode("utf-8")).hexdigest()[:16]
        == confs1[0]["sig_hash"]
    )

    assert len(batches1) == 1
    assert set(batches1[0]["new_reading_ids"]) == {f"r-ok-{i}-s1" for i in range(5)}

    # Slide 2: a new clean reading arrives while bad1 is still in the 20 s window
    ctx.now = 6_000
    s2 = _sensor("ok-0", 3.1, order=2, reading_id="r-ok-0-s2")
    list(
        op.process_element(
            Row(s2.cluster_id, s2.sensor_id, s2.reading_id, s2.model_dump_json()),
            cast(Any, ctx),
        )
    )
    ctx.now = 10_000
    out2 = list(op.on_timer(10_000, cast(Any, ctx)))
    confs2 = [
        json.loads(cast(str, item[1][1]))
        for item in out2
        if isinstance(item, tuple) and item[0] is CONFIRMATION
    ]
    batches2 = [
        json.loads(cast(str, item[1])) for item in out2 if isinstance(item, Row)
    ]

    # bad1 must NOT receive a duplicate UNTRUSTED verdict on slide 2
    assert confs2 == []
    assert batches2[0]["new_reading_ids"] == ["r-ok-0-s2"]


@pytest.mark.asyncio
async def test_model_inference_emits_exactly_one_verdict_per_reading(
    tmp_path: Path,
) -> None:
    meta_path = _write_test_meta(tmp_path)

    # Slide 1: 12 readings each for s-ok & s-bad + 2 for s-slow; slide 2: 3 for s-ok
    sc = StaticCheckWindow(window_seconds=20, slide_seconds=5, emit_window_batches=True)
    sc.open(cast(RuntimeContext, _FakeRuntime()))
    ctx = _FakeCtx(now=1_000)

    expected_rids: set[str] = set()
    for i in range(12):
        for sid, val in (("s-ok", 3.0 + 0.01 * i), ("s-bad", 3.0)):
            s = _sensor(sid, val, order=i, reading_id=f"r-{sid}-{i}")
            expected_rids.add(cast(str, s.reading_id))
            list(
                sc.process_element(
                    Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
                    cast(Any, ctx),
                )
            )
    for i in range(2):
        s = _sensor("s-slow", 3.0 + 0.05 * i, order=i, reading_id=f"r-s-slow-{i}")
        expected_rids.add(cast(str, s.reading_id))
        list(
            sc.process_element(
                Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
                cast(Any, ctx),
            )
        )

    ctx.now = 5_000
    slide1_envelopes = [
        cast(str, item[1])
        for item in sc.on_timer(5_000, cast(Any, ctx))
        if isinstance(item, Row)
    ]

    ctx.now = 6_000
    for i in range(12, 15):
        s = _sensor("s-ok", 3.0 + 0.01 * i, order=i, reading_id=f"r-s-ok-{i}")
        expected_rids.add(cast(str, s.reading_id))
        list(
            sc.process_element(
                Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
                cast(Any, ctx),
            )
        )
    ctx.now = 10_000
    slide2_envelopes = [
        cast(str, item[1])
        for item in sc.on_timer(10_000, cast(Any, ctx))
        if isinstance(item, Row)
    ]

    dfb = DirectFeatureBatch(window_seconds=20, meta_path=str(meta_path), min_rate=0.5)
    dfb.open(cast(RuntimeContext, _FakeRuntime()))

    all_confirmations: list[dict[str, Any]] = []
    batch_rows: list[Row] = []
    for env in (*slide1_envelopes, *slide2_envelopes):
        for item in dfb.process_element(env, cast(ProcessFunction.Context, None)):
            if isinstance(item, tuple) and item[0] is CONFIRMATION:
                all_confirmations.append(json.loads(cast(str, item[1][1])))
            elif isinstance(item, Row):
                batch_rows.append(item)

    class _FakeTriton:
        async def infer_with_version(
            self, _model: str, matrix: np.ndarray, _max_batch: int
        ) -> tuple[np.ndarray, str]:
            # Row 0 (s-ok) normal -> P(normal)=0.97; Row 1 (s-bad) -> P(normal)=0.05
            n = matrix.shape[0]
            probs = np.zeros((n, 3), dtype=np.float32)
            probs[0] = [0.97, 0.02, 0.01]
            if n > 1:
                probs[1] = [0.05, 0.90, 0.05]
            return probs, "1"

        def close(self) -> None:
            pass

    async_op = TritonAsyncInference(meta_path=str(meta_path), window_seconds=20)
    async_op._triton = cast(Any, _FakeTriton())
    async_op.open(cast(RuntimeContext, _FakeRuntime()))

    router = RouteInferenceOutcome()
    for b_row in batch_rows:
        outcomes = await async_op.async_invoke(b_row)
        for out_row in outcomes:
            for routed in router.process_element(
                out_row, cast(ProcessFunction.Context, None)
            ):
                if isinstance(routed, tuple) and routed[0] is CONFIRMATION:
                    all_confirmations.append(json.loads(cast(str, routed[1][1])))

    # Every single reading got EXACTLY ONE confirmation verdict
    seen_rids = [c["reading_id"] for c in all_confirmations]
    assert len(seen_rids) == len(expected_rids)
    assert set(seen_rids) == expected_rids

    by_rid = {c["reading_id"]: c for c in all_confirmations}
    assert by_rid["r-s-ok-0"]["state"] == "TRUSTED"
    assert by_rid["r-s-ok-0"]["trusted"] is True
    assert by_rid["r-s-ok-0"]["reasons"] == []
    assert by_rid["r-s-bad-0"]["state"] == "UNTRUSTED"
    assert by_rid["r-s-bad-0"]["trusted"] is False
    assert by_rid["r-s-bad-0"]["reasons"] == ["sensor_malfunction"]
    assert by_rid["r-s-slow-0"]["state"] == "TRUSTED"
    assert by_rid["r-s-slow-0"]["trusted"] is True


def test_confirmation_jwe_encryption_uses_twin_public_key_in_prod_only(
    tmp_path: Path,
) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )

    # Guardian reads Twin's public key at comm/twin/guardian/public.json
    pub_dir = tmp_path / "comm" / "twin" / "guardian"
    pub_dir.mkdir(parents=True)
    (pub_dir / "public.json").write_text(
        json.dumps({"data": {"public_key": pub_pem, "kid": "twin-k1"}}),
        encoding="utf-8",
    )
    # Twin decrypts with its own private key at comm/twin/guardian/private.json
    (pub_dir / "private.json").write_text(
        json.dumps({"data": {"private_key": priv_pem, "kid": "twin-k1"}}),
        encoding="utf-8",
    )

    verdict = build_confirmation_verdict(
        reading_id="r-z1-wl1-100",
        device_id="z1-wl1",
        trusted=True,
        trust=0.97,
        reasons=[],
    )

    # In dev: plaintext JSON unchanged
    dev_enc = EncryptKeyedJwe(
        vault_secrets_dir=str(tmp_path),
        peer="twin",
        environment="dev",
        encrypt_enabled=True,
    )
    dev_enc.open(cast(RuntimeContext, _FakeRuntime()))
    dev_out = list(dev_enc.process_element(Row("z1-wl1", verdict), cast(Any, None)))
    assert dev_out == [Row("z1-wl1", verdict)]

    # In prod: encrypted compact JWE decryptable by Twin's private key
    prod_enc = EncryptKeyedJwe(
        vault_secrets_dir=str(tmp_path),
        peer="twin",
        environment="prod",
        encrypt_enabled=True,
    )
    prod_enc.open(cast(RuntimeContext, _FakeRuntime()))
    prod_out = list(prod_enc.process_element(Row("z1-wl1", verdict), cast(Any, None)))
    assert len(prod_out) == 1
    assert prod_out[0][0] == "z1-wl1"
    jwe_token = cast(str, prod_out[0][1])
    assert jwe_token != verdict
    assert len(jwe_token.split(".")) == 5

    twin_keyring = VaultJweKeyRing(tmp_path, owner="twin")
    decrypted = twin_keyring.decrypt_from_peer(jwe_token, peer="guardian")
    assert json.loads(decrypted) == json.loads(verdict)


def test_verdict_schema_and_ed25519_signing_in_prod_vault_and_dev_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VERDICT_SIGNING_KEY_FILE", raising=False)
    key = Ed25519PrivateKey.generate()
    pub = key.public_key()
    priv_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("utf-8")

    # Prod Vault path: <vault_secrets_dir>/signing/guardian/private.json
    vault_dir = tmp_path / "vault"
    vault_sign_dir = vault_dir / "signing" / "guardian"
    vault_sign_dir.mkdir(parents=True)
    (vault_sign_dir / "private.json").write_text(
        json.dumps({"data": {"private_key": priv_pem}}),
        encoding="utf-8",
    )

    prod_signer = VerdictSigner(environment="prod", vault_secrets_dir=vault_dir)
    issued = datetime(2026, 11, 28, 10, 45, 1, tzinfo=UTC)
    raw = build_confirmation_verdict(
        device_id="z1-wl-01",
        trusted=True,
        issued_at=issued,
        ttl_seconds=60,
        signer=prod_signer,
    )
    doc = json.loads(raw)

    assert list(doc.keys()) == [
        "verdict_id",
        "reading_id",
        "sig_hash",
        "device_id",
        "state",
        "trusted",
        "trust",
        "reasons",
        "issued_at",
        "expires_at",
        "sig",
    ]
    assert re.fullmatch(r"v-[0-9a-f]{6}", doc["verdict_id"])
    assert re.fullmatch(r"r-z1-wl-01-[0-9a-f]{4}", doc["reading_id"])
    assert doc["device_id"] == "z1-wl-01"
    assert doc["state"] == "TRUSTED"
    assert doc["trusted"] is True
    assert doc["trust"] == 0.97
    assert doc["reasons"] == []
    assert doc["issued_at"] == "2026-11-28T10:45:01Z"
    assert doc["expires_at"] == "2026-11-28T10:46:01Z"
    assert (
        hashlib.sha256(doc["sig"].encode("utf-8")).hexdigest()[:16] == doc["sig_hash"]
    )
    assert verify_confirmation_verdict(doc, pub) is True

    # Tampering with any signed field invalidates verification
    tampered = {**doc, "state": "UNTRUSTED"}
    assert verify_confirmation_verdict(tampered, pub) is False

    # Explicit prod vault_secrets_dir wins even when CI sets VERDICT_SIGNING_KEY_FILE
    ephemeral_other = tmp_path / "other_ci_key.pem"
    ephemeral_other.write_bytes(
        Ed25519PrivateKey.generate().private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    monkeypatch.setenv("VERDICT_SIGNING_KEY_FILE", str(ephemeral_other))
    prod_signer_under_ci = VerdictSigner(
        environment="prod", vault_secrets_dir=vault_dir
    )
    ci_doc = json.loads(
        build_confirmation_verdict(
            device_id="z1-wl-01",
            trusted=True,
            issued_at=issued,
            ttl_seconds=60,
            signer=prod_signer_under_ci,
        )
    )
    assert verify_confirmation_verdict(ci_doc, pub) is True

    # Dev local PEM file path
    dev_key_file = tmp_path / "verdict_signing_key.pem"
    dev_key_file.write_text(priv_pem, encoding="utf-8")
    dev_signer = VerdictSigner(signing_key_file=dev_key_file, environment="dev")
    untrusted_raw = build_confirmation_verdict(
        reading_id="r-z1-wl-01-42",
        device_id="z1-wl-01",
        trusted=False,
        reasons=["out_of_range"],
        issued_at=issued,
        ttl_seconds=60,
        signer=dev_signer,
    )
    untrusted = json.loads(untrusted_raw)
    assert untrusted["reading_id"] == "r-z1-wl-01-42"
    assert untrusted["state"] == "UNTRUSTED"
    assert untrusted["trusted"] is False
    assert untrusted["trust"] == 0.02
    assert untrusted["reasons"] == ["out_of_range"]
    assert verify_confirmation_verdict(untrusted, pub) is True


def test_sliding_window_retains_readings_arriving_past_timer_boundary() -> None:
    """Readings queued ahead of on_timer(T) (arr_ms > T) must not be dropped."""
    op = StaticCheckWindow(window_seconds=20, slide_seconds=5, emit_window_batches=True)
    op.open(cast(RuntimeContext, _FakeRuntime()))
    ctx = _FakeCtx(now=4_995)

    # 3 readings arrive just before the 5_000 ms boundary
    for i in range(3):
        s = _sensor("z1-wl1", 3.0 + 0.01 * i, order=i, reading_id=f"r-pre-{i}")
        list(
            op.process_element(
                Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
                cast(Any, ctx),
            )
        )

    # 2 readings arrive at 5_005 ms (in the same PyFlink bundle) BEFORE on_timer(5_000)
    ctx.now = 5_005
    for i in range(2):
        s = _sensor("z1-wl1", 3.1 + 0.01 * i, order=10 + i, reading_id=f"r-post-{i}")
        list(
            op.process_element(
                Row(s.cluster_id, s.sensor_id, s.reading_id, s.model_dump_json()),
                cast(Any, ctx),
            )
        )

    # Timer for 5_000 fires: emits the 3 pre-boundary readings, retains the 2 post ones
    out1 = list(op.on_timer(5_000, cast(Any, ctx)))
    b1 = [json.loads(cast(str, item[1])) for item in out1 if isinstance(item, Row)]
    assert b1[0]["new_reading_ids"] == ["r-pre-0", "r-pre-1", "r-pre-2"]
    assert ctx.timers[-1] == 10_000

    # Next slide (10_000) fires: emits the 2 post-boundary readings that were retained
    ctx.now = 10_000
    out2 = list(op.on_timer(10_000, cast(Any, ctx)))
    b2 = [json.loads(cast(str, item[1])) for item in out2 if isinstance(item, Row)]
    assert b2[0]["new_reading_ids"] == ["r-post-0", "r-post-1"]

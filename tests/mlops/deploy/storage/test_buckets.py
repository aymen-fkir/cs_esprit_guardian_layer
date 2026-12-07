"""SupabaseBuckets: per-file upsert uploads, folder downloads, transient retries."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from storage3.exceptions import StorageApiError

from guardian_layer.mlops.deploy.exceptions import BucketError
from guardian_layer.mlops.deploy.storage.buckets import SupabaseBuckets, connect_buckets
from guardian_layer.utils.config import SupabaseApiSettings, TritonDeploySettings


@dataclass
class FakeBucketApi:
    bucket: str
    store: FakeStorage

    def upload(self, path: str, file: bytes, file_options: Any = None) -> None:
        self.store.calls.append(("upload", self.bucket, path))
        self.store.fail_next()
        self.store.objects[(self.bucket, path)] = (file, file_options)

    def download(self, path: str) -> bytes:
        self.store.calls.append(("download", self.bucket, path))
        self.store.fail_next()
        return self.store.objects[(self.bucket, path)][0]

    def list(self, path: str | None = None, options: Any = None) -> list[dict]:
        self.store.calls.append(("list", self.bucket, path or ""))
        self.store.fail_next()
        prefix = f"{path}/" if path else ""
        return [
            {"name": key[len(prefix) :], "id": "x"}
            for (bucket, key), _ in sorted(self.store.objects.items())
            if bucket == self.bucket and key.startswith(prefix)
        ]


@dataclass
class FakeStorage:
    objects: dict[tuple[str, str], tuple[bytes, Any]] = field(default_factory=dict)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    errors: list[Exception] = field(default_factory=list)

    def fail_next(self) -> None:
        if self.errors:
            raise self.errors.pop(0)

    def from_(self, bucket: str) -> FakeBucketApi:
        return FakeBucketApi(bucket, self)


def files(tmp_path: Path) -> list[Path]:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "config.pbtxt").write_bytes(b"cfg")
    (tmp_path / "model.ubj").write_bytes(b"model")
    return [tmp_path / "config.pbtxt", tmp_path / "model.ubj"]


def buckets(storage: FakeStorage, retries: int = 2) -> SupabaseBuckets:
    return SupabaseBuckets(storage, retries, backoff_s=0.0, sleep=lambda s: None)


def test_upload_files_puts_each_file_under_prefix_with_upsert(tmp_path: Path) -> None:
    storage = FakeStorage()
    buckets(storage).upload_files("triton-models", "staging/m/3/", files(tmp_path))
    assert storage.objects == {
        ("triton-models", "staging/m/3/config.pbtxt"): (b"cfg", {"upsert": "true"}),
        ("triton-models", "staging/m/3/model.ubj"): (b"model", {"upsert": "true"}),
    }


def test_download_folder_writes_listed_files(tmp_path: Path) -> None:
    storage = FakeStorage()
    store = buckets(storage)
    store.upload_files("triton-models", "m/3/", files(tmp_path / "src"))
    dest = tmp_path / "dest"
    dest.mkdir()
    written = store.download_folder("triton-models", "m/3/", dest)
    assert written == [dest / "config.pbtxt", dest / "model.ubj"]
    assert (dest / "model.ubj").read_bytes() == b"model"
    assert ("list", "triton-models", "m/3") in storage.calls


def test_download_folder_empty_prefix_raises_bucket_error(tmp_path: Path) -> None:
    with pytest.raises(BucketError, match="m/3/"):
        buckets(FakeStorage()).download_folder("triton-models", "m/3/", tmp_path)


def test_transient_error_is_retried(tmp_path: Path) -> None:
    storage = FakeStorage(errors=[httpx.ConnectError("down")])
    buckets(storage).upload_files("triton-models", "m/3/", files(tmp_path))
    assert len([c for c in storage.calls if c[0] == "upload"]) == 3  # 1 retried + 2


def test_server_error_is_retried(tmp_path: Path) -> None:
    storage = FakeStorage(errors=[StorageApiError("busy", "x", 503)])
    buckets(storage).upload_files("triton-models", "m/3/", files(tmp_path))
    assert ("triton-models", "m/3/model.ubj") in storage.objects


def test_permanent_error_is_not_retried(tmp_path: Path) -> None:
    storage = FakeStorage(errors=[StorageApiError("denied", "x", "403")])
    with pytest.raises(BucketError, match="denied"):
        buckets(storage).upload_files("triton-models", "m/3/", files(tmp_path))
    assert len(storage.calls) == 1


def test_retries_exhausted_raise_bucket_error(tmp_path: Path) -> None:
    storage = FakeStorage(errors=[httpx.ReadTimeout("slow")] * 3)
    with pytest.raises(BucketError, match="3 attempts"):
        buckets(storage, retries=2).upload_files("b", "m/3/", files(tmp_path))
    assert len(storage.calls) == 3


def test_connect_buckets_signs_in_as_the_deployer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "supabase_deploy_password.txt").write_text("pw\n")
    seen: dict[str, Any] = {}

    class FakeAuth:
        def sign_in_with_password(self, credentials: dict[str, str]) -> None:
            seen["credentials"] = credentials

    class FakeClient:
        auth = FakeAuth()
        storage = FakeStorage()

    def fake_create_client(url: str, key: str, options: Any = None) -> FakeClient:
        seen.update(url=url, key=key, timeout=options.storage_client_timeout)
        return FakeClient()

    monkeypatch.setattr(
        "guardian_layer.mlops.deploy.storage.buckets.create_client", fake_create_client
    )
    api = SupabaseApiSettings(url="https://x.supabase.co", publishable_key="pk")
    store = connect_buckets(tmp_path, api, TritonDeploySettings(), backoff_s=1.0)
    assert seen == {
        "url": "https://x.supabase.co",
        "key": "pk",
        "timeout": 60,
        "credentials": {"email": "triton-deployer@example.com", "password": "pw"},
    }
    assert store.retries == 3

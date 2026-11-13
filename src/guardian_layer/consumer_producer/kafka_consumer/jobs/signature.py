from __future__ import annotations

import base64
import binascii
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import (
    load_der_public_key,
    load_pem_public_key,
)

from guardian_layer.consumer_producer.kafka_consumer.mcp_client.client import (
    McpToolClient,
)
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


class KeyProvider(Protocol):
    """Protocol for resolving Ed25519 public verification keys."""

    def get(self, device_id: str, refresh: bool = False) -> Ed25519PublicKey | None: ...


@runtime_checkable
class _MultiKeyProvider(Protocol):
    def get_all(
        self, device_id: str, refresh: bool = False
    ) -> list[Ed25519PublicKey]: ...


def parse_ed25519_public_key(raw_key: str) -> Ed25519PublicKey:
    """Parse an Ed25519 public key from PEM or Base64 (raw 32-byte / SPKI DER)."""
    text = raw_key.strip()
    if not text:
        raise ValueError("empty public key")

    if text.startswith("-----BEGIN "):
        key = load_pem_public_key(text.encode("utf-8"))
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError("not an Ed25519 key")
        return key

    raw = base64.b64decode(text, validate=True)
    if len(raw) == 32:
        return Ed25519PublicKey.from_public_bytes(raw)
    key = load_der_public_key(raw)  # SPKI DER fallback
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("not an Ed25519 key")
    return key


def _is_safe_device_id(device_id: str) -> bool:
    return (
        bool(device_id)
        and "/" not in device_id
        and "\\" not in device_id
        and ".." not in device_id
        and "\x00" not in device_id
    )


def _extract_keys_from_text(
    text: str, *, is_json: bool
) -> list[tuple[bytes, Ed25519PublicKey]]:
    stripped = text.strip()
    if not stripped:
        return []

    raw_candidates: list[str] = []
    if is_json or stripped.startswith("{"):
        payload = json.loads(stripped)
        if not isinstance(payload, dict):
            return []
        inner = payload["data"] if isinstance(payload.get("data"), dict) else payload
        fingerprint = inner.get("fingerprint")
        for field_name in ("public_key", "key"):
            val = inner.get(field_name)
            if isinstance(val, str) and val.strip():
                if isinstance(fingerprint, str) and fingerprint:
                    digest = hashlib.sha256(val.encode()).hexdigest()
                    if digest != fingerprint:
                        raise ValueError("public key failed integrity check")
                raw_candidates.append(val)
        prev = inner.get("previous_public_key")
        if isinstance(prev, str) and prev.strip():
            raw_candidates.append(prev)
        extra = inner.get("keys")
        if isinstance(extra, list):
            raw_candidates.extend(k for k in extra if isinstance(k, str) and k.strip())
    else:
        raw_candidates.append(stripped)

    parsed: list[tuple[bytes, Ed25519PublicKey]] = []
    seen: set[bytes] = set()
    for candidate in raw_candidates:
        try:
            key = parse_ed25519_public_key(candidate)
        except (binascii.Error, ValueError) as exc:
            logger.warning("Skipping unusable key in Vault secret: %s", exc)
            continue
        raw_bytes = key.public_bytes_raw()
        if raw_bytes not in seen:
            seen.add(raw_bytes)
            parsed.append((raw_bytes, key))
    return parsed


@dataclass
class _FileKeyCache:
    stamp: tuple[int, int] | None = None
    checked_at: float = 0.0
    current: list[tuple[bytes, Ed25519PublicKey]] = field(default_factory=list)
    retired: list[tuple[float, bytes, Ed25519PublicKey]] = field(default_factory=list)


class DeviceKeyProvider:
    """TTL cache of device public keys, fetched through MCP get_device_key."""

    def __init__(
        self,
        client: McpToolClient,
        ttl_s: float = 300,
        negative_ttl_s: float = 30,
        min_refresh_s: float = 30,
    ):
        self._client = client
        self._ttl = ttl_s
        self._neg_ttl = negative_ttl_s
        self._min_refresh = min_refresh_s
        self._cache: dict[str, tuple[float, Ed25519PublicKey | None]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _parse(b64: str) -> Ed25519PublicKey:
        return parse_ed25519_public_key(b64)

    def get(self, device_id: str, refresh: bool = False) -> Ed25519PublicKey | None:
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(device_id)
            if hit:
                age = now - hit[0]
                limit = self._ttl if hit[1] is not None else self._neg_ttl
                if refresh:
                    if age < self._min_refresh:  # throttle forced refreshes
                        return hit[1]
                elif age < limit:
                    return hit[1]

        b64 = self._client.get_device_key(device_id)  # may raise McpError
        try:
            key = self._parse(b64) if b64 else None
        except (binascii.Error, ValueError):
            key = None

        with self._lock:
            self._cache[device_id] = (time.monotonic(), key)
        return key

    def get_all(self, device_id: str, refresh: bool = False) -> list[Ed25519PublicKey]:
        key = self.get(device_id, refresh=refresh)
        return [key] if key is not None else []


class VaultFileKeyProvider:
    """Reads Ed25519 public keys written by the Vault Agent sidecar volume.

    Automatically detects key rotations on disk and retains previously active
    keys for `rotation_grace_s` seconds so in-flight messages verify cleanly.
    """

    def __init__(
        self,
        secrets_dir: str | Path,
        *,
        channel_key_relpath: str = "comm/twin/guardian/public",
        allow_channel_key: bool = True,
        poll_interval_s: float = 2.0,
        min_refresh_s: float = 1.0,
        rotation_grace_s: float = 3600.0,
    ):
        self._root = Path(secrets_dir)
        self._channel_rel = channel_key_relpath.strip("/")
        self._allow_channel_key = allow_channel_key
        self._poll_interval = poll_interval_s
        self._min_refresh = min_refresh_s
        self._rotation_grace = rotation_grace_s
        self._lock = threading.RLock()
        self._file_caches: dict[Path, _FileKeyCache] = {}
        self._map_caches: dict[str, _FileKeyCache] = {}
        self._map_stamp: tuple[Path, tuple[int, int]] | None = None
        self._map_checked_at: float = 0.0
        self._map_raw: dict[str, Any] = {}

    def _active_from_entry(
        self, entry: _FileKeyCache, now: float
    ) -> list[Ed25519PublicKey]:
        entry.retired = [
            (ts, raw, key)
            for ts, raw, key in entry.retired
            if now - ts <= self._rotation_grace
        ]
        seen = {raw for raw, _ in entry.current}
        keys = [key for _, key in entry.current]
        for _, raw, key in entry.retired:
            if raw not in seen:
                seen.add(raw)
                keys.append(key)
        return keys

    def _update_entry(
        self,
        entry: _FileKeyCache,
        new_keys: list[tuple[bytes, Ed25519PublicKey]],
        now: float,
    ) -> None:
        if not new_keys:
            return
        new_raws = {raw for raw, _ in new_keys}
        retired_now = list(entry.retired)
        for raw, key in entry.current:
            if raw not in new_raws:
                retired_now.append((now, raw, key))
        entry.current = new_keys
        entry.retired = retired_now

    def _read_key_file(self, path: Path, refresh: bool) -> list[Ed25519PublicKey]:
        now = time.monotonic()
        with self._lock:
            entry = self._file_caches.setdefault(path, _FileKeyCache())
            age = now - entry.checked_at
            min_wait = self._min_refresh if refresh else self._poll_interval
            if entry.stamp is not None and age < min_wait:
                return self._active_from_entry(entry, now)

            entry.checked_at = now
            try:
                st = path.stat()
            except OSError:
                return self._active_from_entry(entry, now)

            stamp = (st.st_mtime_ns, st.st_size)
            if stamp == entry.stamp:
                return self._active_from_entry(entry, now)

            try:
                text = path.read_text(encoding="utf-8")
                parsed = _extract_keys_from_text(
                    text, is_json=(path.suffix.lower() == ".json")
                )
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logger.warning("Failed to reload Vault key file %s: %s", path, exc)
                return self._active_from_entry(entry, now)

            if parsed:
                entry.stamp = stamp
                self._update_entry(entry, parsed, now)
            return self._active_from_entry(entry, now)

    def _find_map_file(self) -> Path | None:
        for candidate in (
            self._root / "devices" / "keys.json",
            self._root / "devices.json",
        ):
            if candidate.is_file():
                return candidate
        return None

    def _refresh_map(self, refresh: bool) -> bool:
        """Load per-device JSON map if present. Returns True if a map file exists."""
        now = time.monotonic()
        with self._lock:
            age = now - self._map_checked_at
            min_wait = self._min_refresh if refresh else self._poll_interval
            if self._map_stamp is not None and age < min_wait:
                return True

            self._map_checked_at = now
            map_path = self._find_map_file()
            if map_path is None:
                return False

            try:
                st = map_path.stat()
                stamp = (st.st_mtime_ns, st.st_size)
            except OSError:
                return self._map_stamp is not None

            if self._map_stamp == (map_path, stamp):
                return True

            try:
                raw_data = json.loads(map_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed reading Vault device map %s: %s", map_path, exc)
                return self._map_stamp is not None

            if not isinstance(raw_data, dict):
                return self._map_stamp is not None

            inner = (
                raw_data["data"] if isinstance(raw_data.get("data"), dict) else raw_data
            )
            self._map_raw = inner
            self._map_stamp = (map_path, stamp)

            for dev_id, value in inner.items():
                if not isinstance(dev_id, str):
                    continue
                parsed = self._parse_map_entry(value)
                if parsed:
                    cache = self._map_caches.setdefault(dev_id, _FileKeyCache())
                    self._update_entry(cache, parsed, now)
            return True

    @staticmethod
    def _parse_map_entry(value: Any) -> list[tuple[bytes, Ed25519PublicKey]]:
        if isinstance(value, str):
            return _extract_keys_from_text(value, is_json=False)
        if isinstance(value, dict):
            return _extract_keys_from_text(json.dumps(value), is_json=True)
        if isinstance(value, list):
            combined: list[tuple[bytes, Ed25519PublicKey]] = []
            seen: set[bytes] = set()
            for item in value:
                for raw, key in VaultFileKeyProvider._parse_map_entry(item):
                    if raw not in seen:
                        seen.add(raw)
                        combined.append((raw, key))
            return combined
        return []

    def _find_device_file(self, device_id: str) -> Path | None:
        if not _is_safe_device_id(device_id):
            return None
        devices_dir = self._root / "devices"
        for candidate in (
            devices_dir / f"{device_id}.json",
            devices_dir / f"{device_id}.pem",
            devices_dir / f"{device_id}.pub",
            devices_dir / device_id / "public.json",
            devices_dir / device_id / "public.pem",
        ):
            if candidate.is_file():
                return candidate
        return None

    def has_per_device_store(self) -> bool:
        if self._find_map_file() is not None:
            return True
        devices_dir = self._root / "devices"
        return devices_dir.is_dir() and any(devices_dir.iterdir())

    def _find_channel_file(self) -> Path | None:
        for suffix in (".json", ".pem"):
            candidate = self._root / f"{self._channel_rel}{suffix}"
            if candidate.is_file():
                return candidate
        return None

    def get_all(self, device_id: str, refresh: bool = False) -> list[Ed25519PublicKey]:
        device_file = self._find_device_file(device_id)
        if device_file is not None:
            return self._read_key_file(device_file, refresh=refresh)

        has_map = self._refresh_map(refresh=refresh)
        if has_map:
            now = time.monotonic()
            with self._lock:
                entry = self._map_caches.get(device_id)
                if entry is not None:
                    return self._active_from_entry(entry, now)
            return []

        if self.has_per_device_store():
            return []

        if self._allow_channel_key:
            channel_file = self._find_channel_file()
            if channel_file is not None:
                return self._read_key_file(channel_file, refresh=refresh)

        return []

    def get(self, device_id: str, refresh: bool = False) -> Ed25519PublicKey | None:
        keys = self.get_all(device_id, refresh=refresh)
        return keys[0] if keys else None


class CompositeKeyProvider:
    """Queries Vault file keys first, falling back to MCP when configured."""

    def __init__(
        self,
        primary: VaultFileKeyProvider,
        fallback: DeviceKeyProvider,
    ):
        self._primary = primary
        self._fallback = fallback

    def get_all(self, device_id: str, refresh: bool = False) -> list[Ed25519PublicKey]:
        keys = self._primary.get_all(device_id, refresh=refresh)
        if keys:
            return keys
        return self._fallback.get_all(device_id, refresh=refresh)

    def get(self, device_id: str, refresh: bool = False) -> Ed25519PublicKey | None:
        keys = self.get_all(device_id, refresh=refresh)
        return keys[0] if keys else None


class Ed25519SignatureVerifier:
    def __init__(
        self,
        keys: KeyProvider,
        id_field: str = "device_id",
        sig_field: str = "sig",
    ):
        self._keys = keys
        self.id_field = id_field
        self.sig_field = sig_field

    def _canonical(self, payload: dict[str, Any]) -> bytes:
        body = {k: v for k, v in payload.items() if k != self.sig_field}
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()

    def _get_candidates(
        self, device_id: str, refresh: bool = False
    ) -> list[Ed25519PublicKey]:
        if isinstance(self._keys, _MultiKeyProvider):
            return list(self._keys.get_all(device_id, refresh=refresh))
        key = self._keys.get(device_id, refresh=refresh)
        return [key] if key is not None else []

    def has_key(self, payload: dict[str, Any]) -> bool:
        device_id = payload.get(self.id_field)
        return isinstance(device_id, str) and bool(self._get_candidates(device_id))

    def verify(self, payload: dict[str, Any]) -> bool:
        device_id = payload.get(self.id_field)
        sig_b64 = payload.get(self.sig_field)
        if not isinstance(device_id, str) or not isinstance(sig_b64, str):
            return False
        try:
            sig = base64.b64decode(sig_b64, validate=True)
        except (binascii.Error, ValueError):
            return False

        message = self._canonical(payload)
        for refresh in (False, True):  # second pass handles a rotated key
            keys = self._get_candidates(device_id, refresh=refresh)
            if not keys:
                return False
            for key in keys:
                try:
                    key.verify(sig, message)
                    return True
                except InvalidSignature:
                    continue
        return False

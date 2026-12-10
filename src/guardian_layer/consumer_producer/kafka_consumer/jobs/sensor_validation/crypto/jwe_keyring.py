"""Vault Agent directional JWE key ring with automatic rotation & grace periods."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .exceptions import JweDecryptionError, JweKeyUnavailableError
from .jwe_codec import (
    decrypt_jwe_with_candidates,
    encrypt_jwe,
    load_jwe_private_key,
    load_jwe_public_key,
    parse_jwe_parts,
)

try:
    from guardian_layer.utils.logger import get_logger

    logger = get_logger(__name__)
except ImportError:
    import logging

    logger = logging.getLogger(__name__)


class _ParsedKeyEntry(NamedTuple):
    kid: str | None
    raw_id: bytes
    key: Any
    active_after: float


@dataclass
class _KeyRecord:
    stamp: tuple[tuple[int, int] | None, tuple[int, int] | None] | None = None
    checked_at: float = 0.0
    current: list[_ParsedKeyEntry] = field(default_factory=list)
    previous: list[_ParsedKeyEntry] = field(default_factory=list)
    retired: list[tuple[float, _ParsedKeyEntry]] = field(default_factory=list)


class VaultJweKeyRing:
    """Reads directional Guardian JWE keypairs from Vault Agent's shared volume.

    - Private keys (`comm/guardian/<peer>/private.{json,pem}` + optional
      `private.prev.json`): decrypt inbound JWEs across rotation windows and
      TaskManager restarts.
    - Public keys (`comm/<peer>/guardian/public.{json,pem}` + optional
      `public.prev.json`): encrypt outbound JWEs while respecting ``active_after``
      sender-side overlap timestamps.
    """

    def __init__(
        self,
        secrets_dir: str | Path,
        *,
        owner: str = "guardian",
        poll_interval_s: float = 2.0,
        min_refresh_s: float = 1.0,
        rotation_grace_s: float = 3600.0,
    ):
        self._root = Path(secrets_dir)
        self._owner = owner.strip().lower()
        self._poll_interval = poll_interval_s
        self._min_refresh = min_refresh_s
        self._rotation_grace = rotation_grace_s
        self._lock = threading.RLock()
        self._private_records: dict[str, _KeyRecord] = {}
        self._public_records: dict[str, _KeyRecord] = {}

    @staticmethod
    def _parse_active_after(value: Any) -> float:
        if isinstance(value, bool) or value is None:
            return 0.0
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                return 0.0
        return 0.0

    @classmethod
    def _parse_secret_file(
        cls, path: Path, *, is_private: bool
    ) -> list[_ParsedKeyEntry]:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []

        kid: str | None = None
        active_after = 0.0
        candidates: list[str] = []
        if path.suffix.lower() == ".json" or text.startswith("{"):
            raw_obj = json.loads(text)
            if not isinstance(raw_obj, dict):
                return []
            inner = (
                raw_obj["data"] if isinstance(raw_obj.get("data"), dict) else raw_obj
            )
            kid_val = inner.get("kid")
            if isinstance(kid_val, str) and kid_val:
                kid = kid_val
            active_after = cls._parse_active_after(inner.get("active_after"))
            fingerprint = inner.get("fingerprint")
            field_names = (
                ("private_key", "key", "pem")
                if is_private
                else ("public_key", "key", "pem")
            )
            for fname in field_names:
                val = inner.get(fname)
                if isinstance(val, str) and val.strip():
                    if not is_private and isinstance(fingerprint, str) and fingerprint:
                        digest = hashlib.sha256(val.encode()).hexdigest()
                        if digest != fingerprint:
                            raise ValueError("public key failed integrity check")
                    candidates.append(val)
        else:
            candidates.append(text)

        parsed: list[_ParsedKeyEntry] = []
        for candidate in candidates:
            key = (
                load_jwe_private_key(candidate)
                if is_private
                else load_jwe_public_key(candidate)
            )
            raw_id = candidate.strip().encode("utf-8")
            parsed.append(_ParsedKeyEntry(kid, raw_id, key, active_after))
        return parsed

    def _resolve_paths(self, peer: str, *, is_private: bool) -> list[Path]:
        if is_private:
            base = self._root / "comm" / self._owner / peer
            return [base / "private.json", base / "private.pem"]
        base = self._root / "comm" / peer / self._owner
        return [base / "public.json", base / "public.pem"]

    def _resolve_prev_path(self, peer: str, *, is_private: bool) -> Path:
        if is_private:
            return self._root / "comm" / self._owner / peer / "private.prev.json"
        return self._root / "comm" / peer / self._owner / "public.prev.json"

    @staticmethod
    def _stat_stamp(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _load_peer_record(
        self, peer: str, *, is_private: bool, refresh: bool
    ) -> list[_ParsedKeyEntry]:
        now = time.monotonic()
        records = self._private_records if is_private else self._public_records
        with self._lock:
            record = records.setdefault(peer, _KeyRecord())
            age = now - record.checked_at
            min_wait = self._min_refresh if refresh else self._poll_interval
            if record.stamp is not None and age < min_wait:
                return self._active_entries(record, now)

            record.checked_at = now
            prev_path = self._resolve_prev_path(peer, is_private=is_private)
            prev_stamp = self._stat_stamp(prev_path)

            primary_path: Path | None = None
            primary_stamp: tuple[int, int] | None = None
            for candidate_path in self._resolve_paths(peer, is_private=is_private):
                st_stamp = self._stat_stamp(candidate_path)
                if st_stamp is not None:
                    primary_path = candidate_path
                    primary_stamp = st_stamp
                    break

            combined_stamp = (primary_stamp, prev_stamp)
            if record.stamp is not None and combined_stamp == record.stamp:
                return self._active_entries(record, now)

            loaded_primary: list[_ParsedKeyEntry] = []
            if primary_path is not None:
                try:
                    loaded_primary = self._parse_secret_file(
                        primary_path, is_private=is_private
                    )
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    logger.warning(
                        "Failed to load Vault JWE key %s: %s", primary_path, exc
                    )

            loaded_prev: list[_ParsedKeyEntry] = []
            if prev_stamp is not None:
                try:
                    loaded_prev = self._parse_secret_file(
                        prev_path, is_private=is_private
                    )
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    logger.warning(
                        "Failed to load previous Vault JWE key %s: %s", prev_path, exc
                    )

            if loaded_primary:
                if record.current:
                    new_ids = {entry.raw_id for entry in loaded_primary}
                    for prev_entry in record.current:
                        if prev_entry.raw_id not in new_ids:
                            record.retired.append((now, prev_entry))
                record.current = loaded_primary
                record.previous = loaded_prev
                record.stamp = combined_stamp
            elif loaded_prev:
                record.previous = loaded_prev
                record.stamp = combined_stamp

            return self._active_entries(record, now)

    def _active_entries(self, record: _KeyRecord, now: float) -> list[_ParsedKeyEntry]:
        record.retired = [
            (ts, entry)
            for ts, entry in record.retired
            if now - ts <= self._rotation_grace
        ]
        seen = {entry.raw_id for entry in record.current}
        result: list[_ParsedKeyEntry] = list(record.current)
        for entry in record.previous:
            if entry.raw_id not in seen:
                seen.add(entry.raw_id)
                result.append(entry)
        for _, entry in reversed(record.retired):
            if entry.raw_id not in seen:
                seen.add(entry.raw_id)
                result.append(entry)
        return result

    def _load_peer_keys(
        self, peer: str, *, is_private: bool, refresh: bool
    ) -> list[tuple[str | None, Any]]:
        entries = self._load_peer_record(peer, is_private=is_private, refresh=refresh)
        return [(entry.kid, entry.key) for entry in entries]

    @staticmethod
    def _select_public_entry(
        entries: list[_ParsedKeyEntry], *, now_wall: float | None = None
    ) -> _ParsedKeyEntry:
        """Select active public key respecting ``active_after`` overlap window."""
        current_time = time.time() if now_wall is None else now_wall
        latest = entries[0]
        if latest.active_after <= current_time or len(entries) == 1:
            return latest
        for candidate in entries[1:]:
            if candidate.active_after <= current_time:
                return candidate
        return entries[1]

    def decrypt_from_peer(self, raw_payload: str, peer: str = "twin") -> str:
        """Verify JWE encryption from `peer` and decrypt using Guardian private key."""
        parsed_items, _ = parse_jwe_parts(raw_payload)
        keys = self._load_peer_keys(peer, is_private=True, refresh=False)
        try:
            plaintext = decrypt_jwe_with_candidates(parsed_items, keys)
        except (JweDecryptionError, JweKeyUnavailableError):
            refreshed = self._load_peer_keys(peer, is_private=True, refresh=True)
            if not refreshed:
                raise
            plaintext = decrypt_jwe_with_candidates(parsed_items, refreshed)

        try:
            return plaintext.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JweDecryptionError(
                "Decrypted JWE payload is not valid UTF-8"
            ) from exc

    def encrypt_for_peer(
        self,
        plaintext: bytes | str,
        peer: str = "brain",
        *,
        alg: str | None = None,
        enc: str = "A256GCM",
    ) -> str:
        """Encrypt payload into JWE using peer's public key from Vault."""
        entries = self._load_peer_record(peer, is_private=False, refresh=False)
        if not entries:
            entries = self._load_peer_record(peer, is_private=False, refresh=True)
        if not entries:
            raise JweKeyUnavailableError(
                f"No public encryption key available for peer {peer!r}"
            )
        selected = self._select_public_entry(entries)
        return encrypt_jwe(plaintext, selected.key, kid=selected.kid, alg=alg, enc=enc)

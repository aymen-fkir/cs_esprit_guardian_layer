"""Verify and enrich readings from kafka_consumer before they are buffered."""

import threading
from collections.abc import Mapping
from typing import Any, Protocol

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import ValidationError

from guardian_layer.consumer.reading_crypto import ReadingCrypto
from guardian_layer.utils.log_throttle import LogThrottle
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import TwinDevice

logger = get_logger(__name__)


class TwinClient(Protocol):
    """this class will be remplaced when implemontation"""

    def get_device_key(self, device_id: str) -> str | None: ...

    def list_devices(self, zone_id: str | None = None) -> list[Mapping[str, Any]]: ...


class Validator:
    """Fail closed: a reading is forwarded only once every step has passed."""

    def __init__(
        self,
        client: TwinClient,
        private_key: rsa.RSAPrivateKey,
        zone_id: str | None = None,
        log_interval_seconds: float = 30.0,
    ) -> None:
        self._client = client
        self._crypto = ReadingCrypto(private_key, log_interval_seconds)
        self._zone_id = zone_id
        self._keys: dict[str, Ed25519PublicKey] = {}
        self._keys_lock = threading.Lock()
        # replaced whole on refresh, never mutated: readers need no lock
        self._metadata: dict[str, dict[str, Any]] = {}
        self._refresh_lock = threading.Lock()
        self._throttle = LogThrottle(log_interval_seconds)

    def process(self, message: bytes) -> dict[str, Any] | None:
        """The decrypted, verified, enriched reading, or None to drop it."""
        reading = self._crypto.decrypt(message)
        if reading is None or not self._verify(reading):
            return None
        return self._with_metadata(reading)

    def refresh_metadata(self) -> bool:
        """Reload the zone's device metadata; on failure the old cache stays."""
        with self._refresh_lock:  # one refresh at a time
            try:
                devices = self._client.list_devices(self._zone_id)
            except Exception as error:  # the MCP transport can raise anything
                logger.error(
                    "metadata refresh failed: zone=%s twin call failed (%s)",
                    self._zone_id,
                    type(error).__name__,
                )
                return False
            if not isinstance(devices, list):
                logger.error(
                    "metadata refresh failed: zone=%s answer is not a list",
                    self._zone_id,
                )
                return False

            cache: dict[str, dict[str, Any]] = {}
            for entry in devices:
                try:
                    device = TwinDevice.model_validate(entry)
                except ValidationError:
                    continue
                cache[device.device_id] = device.model_dump(exclude={"device_id"})
            skipped = len(devices) - len(cache)
            if devices and not cache:
                logger.error(
                    "metadata refresh failed: zone=%s all %d entries malformed",
                    self._zone_id,
                    len(devices),
                )
                return False

            self._metadata = cache  # one assignment: readers never see half a cache
            log = logger.warning if skipped else logger.info
            log(
                "metadata cache refreshed: zone=%s devices=%d skipped=%d",
                self._zone_id,
                len(cache),
                skipped,
            )
            return True

    def _with_metadata(self, reading: dict[str, Any]) -> dict[str, Any] | None:
        device_id = reading["device_id"]  # _verify checked it
        metadata = self._metadata.get(device_id)
        if metadata is None:
            self._drop(device_id, "unknown device")
            return None
        return {**reading, "metadata": dict(metadata)}

    def _verify(self, reading: dict[str, Any]) -> bool:
        device_id = reading.get("device_id")
        if not isinstance(device_id, str) or not device_id:
            self._drop(LogThrottle.NO_DEVICE, "missing device_id")
            return False
        signature = self._crypto.decode_signature(reading.get("sig"))
        if signature is None:
            self._drop(device_id, "missing or malformed signature")
            return False
        try:
            key = self._public_key(device_id)
        except ValueError as error:
            self._drop(device_id, "key lookup failed", str(error))
            return False
        try:
            key.verify(signature, self._crypto.signed_bytes(reading))
        except InvalidSignature:
            self._drop(device_id, "signature mismatch")
            return False
        return True

    def _public_key(self, device_id: str) -> Ed25519PublicKey:
        key = self._keys.get(device_id)  # a hit takes no lock
        if key is not None:
            return key
        with self._keys_lock:
            key = self._keys.get(device_id)  # another thread may have fetched it
            if key is None:
                key = self._fetch_key(device_id)
                self._keys[device_id] = key
                logger.info("public key cached: device=%.64s", device_id)
        return key

    def _fetch_key(self, device_id: str) -> Ed25519PublicKey:
        try:
            encoded = self._client.get_device_key(device_id)
        except Exception as error:  # the MCP transport can raise anything
            raise ValueError(f"twin call failed ({type(error).__name__})") from error
        if encoded is None:
            raise ValueError("twin has no key for this device")
        return self._crypto.load_public_key(encoded)

    def _drop(self, device_id: str, reason: str, detail: str = "") -> None:
        suppressed = self._throttle.allow(device_id, reason)
        if suppressed is None:
            return
        logger.warning(
            "reading dropped: device=%.64s %s%s (%d similar suppressed)",
            device_id or "-",
            reason,
            f": {detail}" if detail else "",
            suppressed,
        )

"""Verify and enrich readings from kafka_consumer before they are buffered."""

import asyncio
from typing import Any

from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastmcp import Client
from pydantic import ValidationError

from guardian_layer.consumer.reading_crypto import ReadingCrypto
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import TwinDevice

logger = get_logger(__name__)


class Validator:
    """Fail closed: a reading is forwarded only once every step has passed."""

    def __init__(
        self,
        client: Client,
        private_key: rsa.RSAPrivateKey,
        zone_id: str | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._client = client
        self._crypto = ReadingCrypto(private_key)
        self._zone_id = zone_id
        self._timeout = timeout_seconds
        self._keys: dict[str, Ed25519PublicKey] = {}
        self._keys_lock = asyncio.Lock()
        # replaced whole on refresh, never mutated: readers need no lock
        self._metadata: dict[str, dict[str, Any]] = {}
        self._refresh_lock = asyncio.Lock()

    async def process(self, message: bytes) -> dict[str, Any] | None:
        """The decrypted, verified, enriched reading, or None to drop it."""
        reading = self._crypto.decrypt(message)
        if reading is None or not await self._verify(reading):
            return None
        return self._with_metadata(reading)

    async def refresh_metadata(self) -> bool:
        """Reload the zone's device metadata; on failure the old cache stays."""
        async with self._refresh_lock:  # one refresh at a time
            try:
                devices = await self._call_tool(
                    "list_devices", {"zone_id": self._zone_id}
                )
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

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        result = await self._client.call_tool(name, arguments, timeout=self._timeout)
        # the twin's tools return a list or str | None, which MCP wraps as
        # {"result": ...}; result.data is a wrapper object for the twin's mcp SDK server
        content = result.structured_content
        if not isinstance(content, dict) or "result" not in content:
            raise ValueError(f"{name} gave no structured result")
        return content["result"]

    def _with_metadata(self, reading: dict[str, Any]) -> dict[str, Any] | None:
        device_id = reading["device_id"]  # _verify checked it
        metadata = self._metadata.get(device_id)
        if metadata is None:
            logger.warning("reading dropped: device=%.64s unknown device", device_id)
            return None
        return {**reading, "metadata": dict(metadata)}

    async def _verify(self, reading: dict[str, Any]) -> bool:
        device_id = reading.get("device_id")
        if not isinstance(device_id, str) or not device_id:
            logger.warning("reading dropped: missing device_id")
            return False
        try:
            key = await self._public_key(device_id)
        except ValueError as error:
            logger.warning(
                "reading dropped: device=%.64s key lookup failed: %s", device_id, error
            )
            return False
        if not self._crypto.verify_signature(key, reading):
            logger.warning("reading dropped: device=%.64s invalid signature", device_id)
            return False
        return True

    async def _public_key(self, device_id: str) -> Ed25519PublicKey:
        key = self._keys.get(device_id)  # a hit takes no lock
        if key is not None:
            return key
        async with self._keys_lock:
            key = self._keys.get(device_id)  # another thread may have fetched it
            if key is None:
                key = await self._fetch_key(device_id)
                self._keys[device_id] = key
                logger.info("public key cached: device=%.64s", device_id)
        return key

    async def _fetch_key(self, device_id: str) -> Ed25519PublicKey:
        try:
            encoded = await self._call_tool("get_device_key", {"device_id": device_id})
        except Exception as error:  # the MCP transport can raise anything
            raise ValueError(f"twin call failed ({type(error).__name__})") from error
        if encoded is None:
            raise ValueError("twin has no key for this device")
        return self._crypto.load_public_key(encoded)

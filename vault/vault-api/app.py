"""Vault key-access API.

The API lets trusted services read *public* keys and run decryption inside Vault.
It never returns private key material, and it never accepts a key name or path
that has not been validated against an allowlist.

Endpoints (all except /healthz need ``Authorization: Bearer <API token>``):

    GET  /healthz
    GET  /v1/transit/<name>/public     public key of an allowlisted Transit key
    POST /v1/transit/<name>/decrypt    body {"ciphertext": "vault:vN:..."}
    GET  /v1/mock/<name>/public        public key of a mock test key (KV v2)

Configuration (environment):

    VAULT_ADDR              e.g. https://vault:8200
    VAULT_CACERT            CA/cert file to verify Vault's TLS certificate
    VAULT_APPROLE_ROLE_ID_FILE, VAULT_APPROLE_SECRET_ID_FILE
    VAULT_API_TOKEN_FILE    bearer token that callers must present (>= 32 chars)
    ALLOWED_TRANSIT_KEYS    comma-separated, e.g. dept-a,dept-b,dept-c
"""

from __future__ import annotations

import functools
import hmac
import logging
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests
from flask import Flask, Response, jsonify, request

NAME_RE = re.compile(r"^[a-z][a-z0-9-]{0,62}$")
CIPHERTEXT_RE = re.compile(r"^vault:v[0-9]{1,4}:[A-Za-z0-9+/]{1,8192}={0,2}$")
MOCK_KV_PATH = "mock-rsa"
RSA_KEY_TYPES = frozenset({"rsa-2048", "rsa-3072", "rsa-4096"})
MIN_TOKEN_LENGTH = 32
MAX_BODY_BYTES = 16 * 1024

log = logging.getLogger("vault_api")


class VaultError(Exception):
    """Vault answered with something the API cannot use. Messages never carry data."""


class VaultUnavailable(VaultError):
    """Vault is unreachable or sealed."""


class VaultForbidden(VaultError):
    """The API token was rejected by Vault (re-login may fix it)."""


class VaultNotFound(VaultError):
    pass


class VaultBadRequest(VaultError):
    pass


def read_secret_file(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        value = handle.read().strip()
    if not value:
        raise ValueError(f"secret file is empty: {path}")
    return value


@dataclass(frozen=True)
class VaultSettings:
    addr: str
    role_id_file: str
    secret_id_file: str
    api_token_file: str
    ca_cert: str | None = None
    allowed_transit_keys: frozenset[str] = frozenset()
    timeout: float = 5.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> VaultSettings:
        env = dict(os.environ if env is None else env)
        allowed = frozenset(
            name.strip()
            for name in env.get("ALLOWED_TRANSIT_KEYS", "").split(",")
            if name.strip()
        )
        for name in allowed:
            if not NAME_RE.fullmatch(name):
                raise ValueError(f"invalid key name in ALLOWED_TRANSIT_KEYS: {name!r}")
        return cls(
            addr=env.get("VAULT_ADDR", "https://vault:8200").rstrip("/"),
            role_id_file=env["VAULT_APPROLE_ROLE_ID_FILE"],
            secret_id_file=env["VAULT_APPROLE_SECRET_ID_FILE"],
            api_token_file=env["VAULT_API_TOKEN_FILE"],
            ca_cert=env.get("VAULT_CACERT") or None,
            allowed_transit_keys=allowed,
        )


class VaultClient:
    """Minimal Vault HTTP client authenticated with AppRole.

    The client token is cached in memory only. On a 403 the client logs in again
    once and retries, so a rotated token does not take the API down.
    """

    def __init__(
        self,
        settings: VaultSettings,
        session: requests.Session | None = None,
    ) -> None:
        self._settings = settings
        self._session = session or requests.Session()
        self._token: str | None = None
        self._token_lock = threading.Lock()

    def _send(
        self,
        method: str,
        path: str,
        token: str | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        headers = {"X-Vault-Request": "true"}
        if token:
            headers["X-Vault-Token"] = token
        try:
            response = self._session.request(
                method,
                f"{self._settings.addr}{path}",
                headers=headers,
                timeout=self._settings.timeout,
                verify=self._settings.ca_cert or True,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise VaultUnavailable("vault unreachable") from exc

        status = response.status_code
        if status == 200 or status == 204:
            try:
                return response.json() if response.content else {}
            except ValueError as exc:
                raise VaultError("vault returned invalid JSON") from exc
        if status == 403:
            raise VaultForbidden("vault denied the request")
        if status == 404:
            raise VaultNotFound("not found")
        if status == 400:
            raise VaultBadRequest("vault rejected the request")
        if status in (429, 472, 473, 501, 503):
            # 501/503: uninitialized or sealed. 429/472/473: DR/standby/rate-limit.
            raise VaultUnavailable(f"vault unavailable (HTTP {status})")
        raise VaultError(f"unexpected vault status {status}")

    def _login(self) -> str:
        body = self._send(
            "POST",
            "/v1/auth/approle/login",
            None,
            json={
                "role_id": read_secret_file(self._settings.role_id_file),
                "secret_id": read_secret_file(self._settings.secret_id_file),
            },
        )
        try:
            return str(body["auth"]["client_token"])
        except (KeyError, TypeError) as exc:
            raise VaultError("approle login returned no token") from exc

    def _current_token(self, refresh: bool = False) -> str:
        with self._token_lock:
            if refresh or self._token is None:
                self._token = self._login()
            return self._token

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        token = self._current_token()
        try:
            return self._send(method, path, token, **kwargs)
        except VaultForbidden:
            token = self._current_token(refresh=True)
            return self._send(method, path, token, **kwargs)

    def read_transit_public_key(self, name: str) -> dict[str, Any]:
        body = self._request("GET", f"/v1/transit/keys/{name}")
        data = body["data"]
        if data.get("type") not in RSA_KEY_TYPES:
            raise VaultBadRequest("key is not an RSA key")
        version = str(data["latest_version"])
        return {
            "version": int(version),
            "public_key_pem": data["keys"][version]["public_key"],
        }

    def read_mock_public_key(self, name: str) -> dict[str, Any]:
        body = self._request("GET", f"/v1/secret/data/{MOCK_KV_PATH}/{name}")
        # Only the public field is read. The private key lives at a separate KV
        # path that the API policy does not grant.
        public_pem = body["data"]["data"]["public_key_pem"]
        return {
            "version": body["data"]["metadata"]["version"],
            "public_key_pem": public_pem,
        }

    def transit_decrypt(self, name: str, ciphertext: str) -> str:
        body = self._request(
            "POST",
            f"/v1/transit/decrypt/{name}",
            json={"ciphertext": ciphertext},
        )
        return str(body["data"]["plaintext"])


def _error(status: int, message: str) -> tuple[Response, int]:
    return jsonify({"error": message}), status


def create_app(
    client: Any | None = None,
    settings: VaultSettings | None = None,
    api_token: str | None = None,
) -> Flask:
    """Build the Flask app. Tests pass a fake client and token; production reads env."""
    settings = settings or VaultSettings.from_env()
    if api_token is None:
        api_token = read_secret_file(settings.api_token_file)
    if len(api_token) < MIN_TOKEN_LENGTH:
        raise RuntimeError(f"API token must be at least {MIN_TOKEN_LENGTH} characters")
    if settings.ca_cert is not None and not os.path.isfile(settings.ca_cert):
        # Fail at startup, not as a 500 on every request.
        raise RuntimeError(f"VAULT_CACERT does not exist: {settings.ca_cert}")
    client = client or VaultClient(settings)
    allowed = settings.allowed_transit_keys

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    app.config["JSON_SORT_KEYS"] = False

    @app.after_request
    def _no_store(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def require_token(view: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(view)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            scheme, _, presented = request.headers.get("Authorization", "").partition(
                " "
            )
            if scheme != "Bearer" or not hmac.compare_digest(
                presented.encode(), api_token.encode()
            ):
                return _error(401, "unauthorized")
            return view(*args, **kwargs)

        return wrapper

    def valid_name(name: str) -> bool:
        return bool(NAME_RE.fullmatch(name))

    def vault_call(fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except VaultNotFound:
            return _error(404, "not found")
        except VaultBadRequest:
            return _error(400, "invalid request")
        except VaultUnavailable:
            return _error(503, "vault unavailable")
        except VaultError:
            log.error("vault request failed", exc_info=False)
            return _error(502, "vault error")

    @app.get("/healthz")
    def healthz() -> Any:
        return {"status": "ok"}

    @app.get("/v1/transit/<name>/public")
    @require_token
    def transit_public(name: str) -> Any:
        if not valid_name(name) or name not in allowed:
            return _error(404, "not found")
        result = vault_call(client.read_transit_public_key, name)
        if isinstance(result, dict) and "public_key_pem" in result:
            return {"name": name, "source": "transit", **result}
        return result

    @app.post("/v1/transit/<name>/decrypt")
    @require_token
    def transit_decrypt(name: str) -> Any:
        if not valid_name(name) or name not in allowed:
            return _error(404, "not found")
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or set(payload) != {"ciphertext"}:
            return _error(400, 'body must be {"ciphertext": "vault:vN:..."}')
        ciphertext = payload["ciphertext"]
        if not isinstance(ciphertext, str) or not CIPHERTEXT_RE.fullmatch(ciphertext):
            return _error(400, "invalid ciphertext")
        result = vault_call(client.transit_decrypt, name, ciphertext)
        if isinstance(result, str):
            return {"plaintext_b64": result}
        return result

    @app.get("/v1/mock/<name>/public")
    @require_token
    def mock_public(name: str) -> Any:
        if not valid_name(name):
            return _error(404, "not found")
        result = vault_call(client.read_mock_public_key, name)
        if isinstance(result, dict) and "public_key_pem" in result:
            return {"name": name, "source": "mock", **result}
        return result

    return app

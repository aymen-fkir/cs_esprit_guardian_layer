import json
import os

import pytest
import requests
from app import (
    VaultClient,
    VaultError,
    VaultForbidden,
    VaultSettings,
    VaultUnavailable,
    create_app,
)
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

TOKEN = "t" * 40  # >= 32 chars, test value only


@pytest.fixture(scope="module")
def mock_key_pair():
    # Mock RSA-4096 key pair used only in tests (matches the Transit key size).
    private = rsa.generate_private_key(public_exponent=65537, key_size=4096)
    public_pem = (
        private.public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode()
    )
    private_pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    return public_pem, private_pem


class FakeVault:
    """Stands in for VaultClient. Only exposes the operations the API may use."""

    def __init__(self, public_pem: str, private_pem: str) -> None:
        self.calls: list[tuple] = []
        self._public = public_pem
        # Stored so tests can prove the API never hands it out.
        self._private = private_pem

    def read_transit_public_key(self, name):
        self.calls.append(("transit_public", name))
        return {"version": 1, "public_key_pem": self._public}

    def read_mock_public_key(self, name):
        self.calls.append(("mock_public", name))
        return {"version": 1, "public_key_pem": self._public}

    def transit_decrypt(self, name, ciphertext):
        self.calls.append(("decrypt", name, ciphertext))
        return "cGxhaW4="


@pytest.fixture
def fake(mock_key_pair):
    return FakeVault(*mock_key_pair)


@pytest.fixture
def client(fake):
    settings = VaultSettings(
        addr="https://vault.test",
        role_id_file="unused",
        secret_id_file="unused",
        api_token_file="unused",
        allowed_transit_keys=frozenset({"dept-a", "dept-b"}),
    )
    app = create_app(client=fake, settings=settings, api_token=TOKEN)
    app.testing = True
    return app.test_client()


AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_healthz_needs_no_token(client) -> None:
    assert client.get("/healthz").status_code == 200


@pytest.mark.parametrize(
    "path",
    ["/v1/transit/dept-a/public", "/v1/mock/mock-rsa-test/public"],
)
def test_rejects_missing_or_wrong_token(client, path) -> None:
    assert client.get(path).status_code == 401
    bad = {"Authorization": "Bearer " + "x" * 40}
    assert client.get(path, headers=bad).status_code == 401
    assert client.get(path, headers={"Authorization": "Basic abc"}).status_code == 401


def test_transit_public_key_returned(client, fake, mock_key_pair) -> None:
    response = client.get("/v1/transit/dept-a/public", headers=AUTH)

    assert response.status_code == 200
    body = response.get_json()
    assert body["source"] == "transit"
    assert body["public_key_pem"] == mock_key_pair[0]
    assert response.headers["Cache-Control"] == "no-store"


def test_response_never_contains_private_key(client, mock_key_pair) -> None:
    private_pem = mock_key_pair[1]
    paths = [
        ("GET", "/v1/transit/dept-a/public", None),
        ("GET", "/v1/mock/mock-rsa-test/public", None),
    ]
    for method, path, body in paths:
        response = client.open(path, method=method, headers=AUTH, json=body)
        assert private_pem.encode() not in response.data
        assert b"PRIVATE KEY" not in response.data


@pytest.mark.parametrize(
    "name",
    [
        "dept-c",  # valid name, not on the allowlist
        "../secret",
        "dept-a/../../sys",
        "DEPT-A",
        "dept-a;rm",
        "dept-a%00",
        "a" * 80,
        "",
    ],
)
def test_unlisted_or_malicious_names_return_404(client, fake, name) -> None:
    response = client.get(f"/v1/transit/{name}/public", headers=AUTH)

    assert response.status_code == 404
    assert fake.calls == []  # never reached Vault


def test_mock_name_validation_blocks_path_injection(client, fake) -> None:
    for name in ["../../transit/keys/dept-a", "x/y", "mock%2Fprivate", "-leading"]:
        response = client.get(f"/v1/mock/{name}/public", headers=AUTH)
        assert response.status_code == 404
    assert fake.calls == []


def test_decrypt_forwards_valid_ciphertext(client, fake) -> None:
    response = client.post(
        "/v1/transit/dept-a/decrypt",
        headers=AUTH,
        json={"ciphertext": "vault:v1:abcdEFGH=="},
    )

    assert response.status_code == 200
    assert response.get_json() == {"plaintext_b64": "cGxhaW4="}
    assert fake.calls[-1] == ("decrypt", "dept-a", "vault:v1:abcdEFGH==")


@pytest.mark.parametrize(
    "payload",
    [
        {"ciphertext": "vault:v1:abc", "extra": 1},  # unexpected field
        {"ciphertext": 123},  # wrong type
        {"ciphertext": "AAAA"},  # not Transit format
        {"ciphertext": "vault:v1:abc'; DROP TABLE x;--"},  # injection shape
        {"ciphertext": "vault:v1:" + "A" * 9000},  # too long
        {},
        ["vault:v1:abc"],
    ],
)
def test_decrypt_rejects_malformed_bodies(client, fake, payload) -> None:
    response = client.post("/v1/transit/dept-a/decrypt", headers=AUTH, json=payload)

    assert response.status_code == 400
    assert not any(call[0] == "decrypt" for call in fake.calls)


def test_decrypt_rejects_non_json(client) -> None:
    response = client.post(
        "/v1/transit/dept-a/decrypt",
        headers={**AUTH, "Content-Type": "text/plain"},
        data="vault:v1:abc",
    )
    assert response.status_code == 400


def test_oversized_body_rejected(client) -> None:
    response = client.post(
        "/v1/transit/dept-a/decrypt",
        headers=AUTH,
        data=json.dumps({"ciphertext": "vault:v1:" + "A" * 20000}),
        content_type="application/json",
    )
    assert response.status_code == 413


def test_error_messages_do_not_leak_details(mock_key_pair) -> None:
    class Failing(FakeVault):
        def read_transit_public_key(self, name):
            raise VaultError("internal detail: policy path secret/xyz")

    settings = VaultSettings(
        "https://v", "a", "b", "c", allowed_transit_keys=frozenset({"dept-a"})
    )
    app = create_app(client=Failing(*mock_key_pair), settings=settings, api_token=TOKEN)
    response = app.test_client().get("/v1/transit/dept-a/public", headers=AUTH)

    assert response.status_code == 502
    assert response.get_json() == {"error": "vault error"}


def test_vault_unavailable_maps_to_503(mock_key_pair) -> None:
    class Down(FakeVault):
        def transit_decrypt(self, name, ciphertext):
            raise VaultUnavailable("sealed")

    settings = VaultSettings(
        "https://v", "a", "b", "c", allowed_transit_keys=frozenset({"dept-a"})
    )
    app = create_app(client=Down(*mock_key_pair), settings=settings, api_token=TOKEN)
    response = app.test_client().post(
        "/v1/transit/dept-a/decrypt",
        headers=AUTH,
        json={"ciphertext": "vault:v1:abcd=="},
    )
    assert response.status_code == 503


def test_short_api_token_refused(fake) -> None:
    with pytest.raises(RuntimeError, match="at least 32"):
        create_app(
            client=fake,
            settings=VaultSettings("https://v", "a", "b", "c"),
            api_token="short",
        )


def test_settings_reject_bad_allowlist_entry() -> None:
    with pytest.raises(ValueError, match="invalid key name"):
        VaultSettings.from_env(
            {
                "VAULT_APPROLE_ROLE_ID_FILE": "a",
                "VAULT_APPROLE_SECRET_ID_FILE": "b",
                "VAULT_API_TOKEN_FILE": "c",
                "ALLOWED_TRANSIT_KEYS": "dept-a,../etc",
            }
        )


# --- VaultClient behaviour, using a scripted HTTP session -------------------


class ScriptedResponse:
    def __init__(self, status: int, body: dict | None = None) -> None:
        self.status_code = status
        self._body = body
        self.content = json.dumps(body).encode() if body is not None else b""

    def json(self):
        return self._body


class ScriptedSession:
    def __init__(self, responses, error=None) -> None:
        self.responses = list(responses)
        self.error = error
        self.requests_seen: list[dict] = []

    def request(self, method, url, **kwargs):
        self.requests_seen.append({"method": method, "url": url, **kwargs})
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


@pytest.fixture
def secret_files(tmp_path):
    files = {}
    for key, value in {
        "role": "role-id-value",
        "secret": "secret-id-value",
        "token": TOKEN,
    }.items():
        path = tmp_path / key
        path.write_text(value)
        files[key] = str(path)
    return files


def _settings(files) -> VaultSettings:
    return VaultSettings(
        addr="https://vault.test",
        role_id_file=files["role"],
        secret_id_file=files["secret"],
        api_token_file=files["token"],
        ca_cert="/run/vault-tls/vault-cert.pem",
    )


def test_client_logs_in_and_reuses_token(secret_files) -> None:
    session = ScriptedSession(
        [
            ScriptedResponse(200, {"auth": {"client_token": "tok-1"}}),
            ScriptedResponse(
                200,
                {
                    "data": {
                        "type": "rsa-4096",
                        "latest_version": 1,
                        "keys": {"1": {"public_key": "PUB"}},
                    }
                },
            ),
            ScriptedResponse(
                200,
                {
                    "data": {
                        "type": "rsa-4096",
                        "latest_version": 1,
                        "keys": {"1": {"public_key": "PUB"}},
                    }
                },
            ),
        ]
    )
    vault = VaultClient(_settings(secret_files), session=session)

    vault.read_transit_public_key("dept-a")
    vault.read_transit_public_key("dept-a")

    login, first, second = session.requests_seen
    assert login["url"].endswith("/v1/auth/approle/login")
    assert login["json"] == {"role_id": "role-id-value", "secret_id": "secret-id-value"}
    assert login["verify"] == "/run/vault-tls/vault-cert.pem"  # TLS is verified
    assert first["headers"]["X-Vault-Token"] == "tok-1"
    assert second["headers"]["X-Vault-Token"] == "tok-1"
    assert len(session.requests_seen) == 3  # one login only


def test_client_relogins_once_on_forbidden(secret_files) -> None:
    session = ScriptedSession(
        [
            ScriptedResponse(200, {"auth": {"client_token": "old"}}),
            ScriptedResponse(403),
            ScriptedResponse(200, {"auth": {"client_token": "new"}}),
            ScriptedResponse(200, {"data": {"plaintext": "cGxhaW4="}}),
        ]
    )
    vault = VaultClient(_settings(secret_files), session=session)

    assert vault.transit_decrypt("dept-a", "vault:v1:abcd==") == "cGxhaW4="
    assert session.requests_seen[-1]["headers"]["X-Vault-Token"] == "new"


def test_client_gives_up_after_second_forbidden(secret_files) -> None:
    session = ScriptedSession(
        [
            ScriptedResponse(200, {"auth": {"client_token": "a"}}),
            ScriptedResponse(403),
            ScriptedResponse(200, {"auth": {"client_token": "b"}}),
            ScriptedResponse(403),
        ]
    )
    vault = VaultClient(_settings(secret_files), session=session)

    with pytest.raises(VaultForbidden):
        vault.transit_decrypt("dept-a", "vault:v1:abcd==")


def test_sealed_vault_is_unavailable(secret_files) -> None:
    session = ScriptedSession([ScriptedResponse(503)])
    vault = VaultClient(_settings(secret_files), session=session)

    with pytest.raises(VaultUnavailable):
        vault._login()


def test_unreachable_vault_is_unavailable(secret_files) -> None:
    session = ScriptedSession([], error=requests.ConnectionError("refused"))
    vault = VaultClient(_settings(secret_files), session=session)

    with pytest.raises(VaultUnavailable):
        vault._login()


def test_non_rsa_transit_key_refused(secret_files) -> None:
    session = ScriptedSession(
        [
            ScriptedResponse(200, {"auth": {"client_token": "tok"}}),
            ScriptedResponse(
                200,
                {
                    "data": {
                        "type": "aes256-gcm96",
                        "latest_version": 1,
                        "keys": {"1": {}},
                    }
                },
            ),
        ]
    )
    vault = VaultClient(_settings(secret_files), session=session)

    with pytest.raises(VaultError, match="not an RSA key"):
        vault.read_transit_public_key("dept-a")


# --- Integration against a live Vault (opt-in) ------------------------------

LIVE = os.getenv("VAULT_INTEGRATION") == "1"


@pytest.mark.skipif(
    not LIVE, reason="set VAULT_INTEGRATION=1 with a running, unsealed Vault"
)
def test_live_mock_public_key_is_rsa() -> None:
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    settings = VaultSettings.from_env()
    client = VaultClient(settings)
    key = client.read_mock_public_key("mock-rsa-test")
    parsed = load_pem_public_key(key["public_key_pem"].encode())

    assert isinstance(parsed, rsa.RSAPublicKey)


def test_missing_ca_file_fails_at_startup(fake, tmp_path) -> None:
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    settings = VaultSettings(
        "https://v", "a", "b", str(token_file), ca_cert=str(tmp_path / "missing.pem")
    )
    with pytest.raises(RuntimeError, match="VAULT_CACERT does not exist"):
        create_app(client=fake, settings=settings, api_token=TOKEN)

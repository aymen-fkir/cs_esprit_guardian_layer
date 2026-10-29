import time

import hvac
import pytest
import rotate_keys
import setup_policies
from hvac.exceptions import Forbidden, InvalidRequest

from guardian_layer.utils import vault_keys

ALL_PATHS = {
    f"comm/{a}/{b}/{k}" for a, b in rotate_keys.PAIRS for k in ("private", "public")
}


def expected(role):
    svc = role.removesuffix("-app")
    peers = [s for s in rotate_keys.SERVICES if s != svc]
    return {f"comm/{svc}/{p}/private" for p in peers} | {
        f"comm/{p}/{svc}/public" for p in peers
    }


def read(c, path, version=None):
    return c.secrets.kv.v2.read_secret_version(
        path=path, version=version, mount_point="secret", raise_on_deleted_version=True
    )


@pytest.fixture
def keys(clients):
    assert rotate_keys.rotate_all(clients["rotator"]) == 0


@pytest.mark.parametrize("role", ["guardian-app", "twin-app", "brain-app"])
def test_service_reads_only_its_own_secrets(keys, clients, role):
    c = clients[role]
    for path in ALL_PATHS:
        if path in expected(role):
            assert read(c, path)
        else:
            with pytest.raises(Forbidden):
                read(c, path)


@pytest.mark.parametrize("role", ["guardian-app", "twin-app", "brain-app"])
def test_services_cannot_write(clients, role):
    with pytest.raises(Forbidden):
        clients[role].secrets.kv.v2.create_or_update_secret(
            "comm/guardian/twin/private", {"x": 1}, mount_point="secret"
        )


def test_unauthenticated_access_denied(keys, admin):
    with pytest.raises(Forbidden):
        read(hvac.Client(url=admin.url), "comm/guardian/twin/public")


def test_rotator_cannot_read_private_keys(keys, clients):
    with pytest.raises(Forbidden):
        read(clients["rotator"], "comm/guardian/twin/private")


def test_rotation_creates_new_version_and_keeps_previous(keys, clients):
    g, path = clients["guardian-app"], "comm/twin/guardian/public"
    before = read(g, path)["data"]["metadata"]["version"]
    assert rotate_keys.rotate_all(clients["rotator"]) == 0
    assert read(g, path)["data"]["metadata"]["version"] == before + 1
    assert read(g, path, version=before)  # previous version still readable


def test_signing_key_waits_for_overlap(clients):
    r, g, t = clients["rotator"], clients["guardian-app"], clients["twin-app"]
    assert rotate_keys.rotate_all(r, overlap=0) == 0
    old_kid, _ = vault_keys.signing_key(g, "guardian", "twin")
    assert rotate_keys.rotate_all(r, overlap=3600) == 0
    kid, _ = vault_keys.signing_key(g, "guardian", "twin")
    assert kid == old_kid  # still the old key during the overlap window
    accepted = vault_keys.verification_keys(t, "guardian", "twin")
    assert old_kid in accepted  # peer still accepts it
    future_kid, _ = vault_keys.signing_key(
        g, "guardian", "twin", now=time.time() + 3601
    )
    assert (
        future_kid != old_kid and future_kid in accepted
    )  # and already knows the new one


def test_failed_rotation_raises_alert(clients, monkeypatch):
    alerts = []
    monkeypatch.setattr(rotate_keys, "alert", lambda: alerts.append(True))

    def boom(*a, **k):
        raise RuntimeError("vault down")

    monkeypatch.setattr(rotate_keys, "rotate_pair", boom)
    assert rotate_keys.rotate_all(clients["rotator"]) == len(rotate_keys.PAIRS)
    assert alerts == [True]


def test_revoked_token_is_denied(keys, admin):
    c = setup_policies.approle_client(admin, "twin-app")
    assert read(c, "comm/twin/brain/private")
    c.auth.token.revoke_self()
    with pytest.raises(Forbidden):
        read(c, "comm/twin/brain/private")


def test_destroyed_secret_id_cannot_login(admin):
    role_id = admin.auth.approle.read_role_id("brain-app")["data"]["role_id"]
    secret_id = admin.auth.approle.generate_secret_id("brain-app")["data"]["secret_id"]
    admin.auth.approle.destroy_secret_id("brain-app", secret_id)
    with pytest.raises(InvalidRequest):
        hvac.Client(url=admin.url).auth.approle.login(
            role_id=role_id, secret_id=secret_id
        )


def test_audit_device_enabled(admin):
    assert "file/" in admin.sys.list_enabled_audit_devices()["data"]


def test_tampered_public_key_is_rejected(keys, clients):
    r, t = clients["rotator"], clients["twin-app"]
    data = read(t, "comm/guardian/twin/public")["data"]["data"]
    r.secrets.kv.v2.create_or_update_secret(
        "comm/guardian/twin/public",
        {**data, "public_key": data["public_key"] + "x"},
        mount_point="secret",
    )
    with pytest.raises(ValueError):
        vault_keys.verification_keys(t, "guardian", "twin")


def test_alert_urls_are_read_from_env_file(tmp_path, monkeypatch):
    for service in rotate_keys.SERVICES:
        monkeypatch.delenv(f"{service.upper()}_ROTATION_URL", raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "GUARDIAN_ROTATION_URL=http://g/rotate\n"
        "TWIN_ROTATION_URL=http://t/rotate\n"
        "POSTGRES_USER=ignored\n"
    )
    settings = rotate_keys.RotationSettings(_env_file=env)
    assert rotate_keys.alert_urls(settings) == {
        "guardian": "http://g/rotate",
        "twin": "http://t/rotate",
    }


def test_alert_posts_rotation_true_to_each_url(monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

    def fake_post(url, **kwargs):
        calls.append((url, kwargs["json"]))
        return Response()

    monkeypatch.setattr(
        rotate_keys, "alert_urls", lambda settings=None: {"twin": "http://t/rotate"}
    )
    monkeypatch.setattr(rotate_keys.httpx, "post", fake_post)
    rotate_keys.alert()
    assert calls == [("http://t/rotate", {"rotation": True})]

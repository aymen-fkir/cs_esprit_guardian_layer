import os
import pathlib
import sys

import hvac
import pytest

os.environ.setdefault("ROTATION_KEY_SIZE", "2048")  # faster tests
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "vault"))
import setup_policies  # noqa: E402


@pytest.fixture(scope="session")
def admin():
    addr, token = os.getenv("VAULT_TEST_ADDR"), os.getenv("VAULT_TEST_TOKEN")
    if not (addr and token):
        pytest.skip("set VAULT_TEST_ADDR and VAULT_TEST_TOKEN")
    c = hvac.Client(url=addr, token=token)
    assert c.is_authenticated()
    setup_policies.setup(c)
    return c


@pytest.fixture
def clients(admin):
    return {r: setup_policies.approle_client(admin, r) for r in setup_policies.ROLES}

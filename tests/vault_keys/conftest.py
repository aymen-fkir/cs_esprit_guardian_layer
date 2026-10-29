import os
import sys
from pathlib import Path

import hvac
import pytest

from guardian_layer.utils.helpers import find_project_root

os.environ.setdefault("ROTATION_KEY_SIZE", "2048")  # faster tests
_root = find_project_root(Path(__file__).parent)
assert _root is not None, "project root not found"
sys.path.insert(0, str(_root / "vault"))
import setup_policies  # noqa: E402


@pytest.fixture(scope="session")
def admin():
    addr, token = os.getenv("VAULT_TEST_ADDR"), os.getenv("VAULT_TEST_TOKEN")
    if not (addr and token):
        pytest.skip("set VAULT_TEST_ADDR and VAULT_TEST_TOKEN")
    client = hvac.Client(url=addr, token=token)
    assert client.is_authenticated()
    setup_policies.setup(client)
    return client


@pytest.fixture
def clients(admin):
    return {r: setup_policies.approle_client(admin, r) for r in setup_policies.ROLES}

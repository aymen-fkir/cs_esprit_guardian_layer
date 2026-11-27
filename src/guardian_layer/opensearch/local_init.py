"""Dev only: create the least-privilege Fluent Bit user on the local OpenSearch.

Aiven manages its users itself; this is for docker-compose.opensearch-local.yml.
Needs secrets/opensearch_fluentbit_password.txt, and the same value in
secrets/opensearch_fluentbit.conf as "@SET OPENSEARCH_PASSWORD=<value>" for Fluent Bit
(full flow in the header of docker-compose.opensearch-local.yml).
Run: GUARDIAN_LAYER_LOG=INFO GUARDIAN_OPENSEARCH_CONFIG=config/opensearch.local.yaml \
    uv run python -m guardian_layer.opensearch.local_init
"""

from pathlib import Path
from typing import Any, Literal

import httpx
from tenacity.wait import wait_base

from guardian_layer.opensearch.client import build_retrying, send
from guardian_layer.opensearch.documents import SetupResult
from guardian_layer.opensearch.main import build_client, read_password
from guardian_layer.opensearch.settings import get_opensearch_settings
from guardian_layer.utils.logger import get_logger

# explicit name: run with -m, __name__ is "__main__", outside the project logger
logger = get_logger("guardian_layer.opensearch.local_init")

ROLE = "fluentbit_ingest"
FLUENTBIT_USER = "fluentbit"
FLUENTBIT_PASSWORD_FILE = Path("secrets/opensearch_fluentbit_password.txt")
SECURITY_API = "/_plugins/_security/api"

ROLE_BODY: dict[str, Any] = {
    "cluster_permissions": ["indices:data/write/bulk"],
    "index_permissions": [
        {
            "index_patterns": ["logs-*"],
            # bulk-index docs and create daily indices; no read, update or delete
            # (the "write" action group would also allow deleting documents)
            "allowed_actions": [
                "indices:data/write/index",
                "indices:data/write/bulk*",
                "create_index",
                "indices:admin/mapping/put",
            ],
        }
    ],
}


def create_ingest_role(
    http: httpx.Client,
    user: str,
    password: str,
    max_attempts: int,
    wait: wait_base | None = None,
) -> SetupResult:
    """PUT the role, the internal user and the mapping (each PUT is an upsert)."""
    retrying = build_retrying(max_attempts, wait)
    role = retrying(
        send, http, "PUT", f"{SECURITY_API}/roles/{ROLE}", False, json=ROLE_BODY
    )
    retrying(
        send,
        http,
        "PUT",
        f"{SECURITY_API}/internalusers/{user}",
        False,
        json={"password": password},
    )
    retrying(
        send,
        http,
        "PUT",
        f"{SECURITY_API}/rolesmapping/{ROLE}",
        False,
        json={"users": [user]},
    )
    action: Literal["created", "updated"] = (
        "created" if role.status_code == 201 else "updated"
    )
    return SetupResult(ROLE, action)


def main() -> None:
    settings = get_opensearch_settings()
    password = read_password(FLUENTBIT_PASSWORD_FILE)
    with build_client(settings) as http:
        result = create_ingest_role(
            http, FLUENTBIT_USER, password, settings.max_attempts
        )
    logger.info("opensearch %s %s", result.name, result.action)


if __name__ == "__main__":
    main()

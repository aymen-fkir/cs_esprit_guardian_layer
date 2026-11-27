"""Apply the log retention policy and index template (run once, idempotent).

Run: GUARDIAN_LAYER_LOG=INFO uv run python -m guardian_layer.opensearch.main
(INFO shows the result lines.) Local stack: add
GUARDIAN_OPENSEARCH_CONFIG=config/opensearch.local.yaml; the full flow is in the
header of docker-compose.opensearch-local.yml.
"""

from pathlib import Path

import httpx

from guardian_layer.opensearch.client import LogIndexSetup
from guardian_layer.opensearch.exceptions import MissingSecretError
from guardian_layer.opensearch.settings import (
    OpenSearchSettings,
    get_opensearch_settings,
)
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.logger import get_logger

# explicit name: run with -m, __name__ is "__main__", outside the project logger
logger = get_logger("guardian_layer.opensearch.main")


def resolve_path(path: Path) -> Path:
    root = find_project_root()
    # an absolute path wins over the root in "/"
    return path if root is None else root / path


def read_password(path: Path) -> str:
    try:
        password = resolve_path(path).read_text(encoding="utf-8").strip()
    except OSError as error:
        raise MissingSecretError(f"cannot read {path}: {error}") from error
    if not password:
        raise MissingSecretError(f"{path} is empty")
    return password


def build_client(settings: OpenSearchSettings) -> httpx.Client:
    return httpx.Client(
        base_url=f"https://{settings.host}:{settings.port}",
        auth=(settings.user, read_password(settings.password_file)),
        verify=str(resolve_path(settings.ca_file)),
        timeout=settings.request_timeout_s,
    )


def main() -> None:
    settings = get_opensearch_settings()
    with build_client(settings) as http:
        setup = LogIndexSetup(http, settings)
        for result in (setup.apply_policy(), setup.apply_template()):
            logger.info("opensearch %s %s", result.name, result.action)


if __name__ == "__main__":
    main()

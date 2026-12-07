"""Create or update the MLflow webhook that starts a deploy on approval (spec §4).

Run once by the mlflow-webhook-init service; safe to rerun. Webhooks are an admin
operation in MLflow, so this logs in as admin, not as the airflow user.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.credentials import read_secret_file
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

EVENT: Final = "model_version_tag.set"
ACTIVE: Final = "ACTIVE"
PAGE_SIZE = 100
ADMIN_USER = "admin"
ADMIN_PASSWORD_FILE = "mlflow_admin_password.txt"
SECRET_FILE = "mlflow_webhook_secret.txt"


class WebhookRegistrar:
    def __init__(self, client: MlflowClient) -> None:
        self.client = client

    def _find(self, name: str) -> str | None:
        token = None
        while True:
            page = self.client.list_webhooks(max_results=PAGE_SIZE, page_token=token)
            for hook in page:
                if hook.name == name:
                    return hook.webhook_id
            token = page.token
            if not token:
                return None

    def ensure(self, name: str, url: str, secret: str) -> str:
        existing = self._find(name)
        if existing is None:
            created = self.client.create_webhook(
                name=name,
                url=url,
                events=[EVENT],
                description="Starts triton_export when a version is approved (#145)",
                secret=secret,
                status=ACTIVE,
            )
            logger.info("Created MLflow webhook %s -> %s", name, url)
            return created.webhook_id
        self.client.update_webhook(
            existing, url=url, events=[EVENT], secret=secret, status=ACTIVE
        )
        logger.info("Updated MLflow webhook %s -> %s", name, url)
        return existing


def ensure_webhook() -> None:
    """Entry point of mlflow-webhook-init; MLFLOW_TRACKING_URI comes from env."""
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("no project root above the current directory")
    hook = get_settings().mlflow_webhook
    os.environ["MLFLOW_TRACKING_USERNAME"] = ADMIN_USER
    os.environ["MLFLOW_TRACKING_PASSWORD"] = read_secret_file(root, ADMIN_PASSWORD_FILE)
    WebhookRegistrar(MlflowClient()).ensure(
        hook.webhook_name, hook.receiver_url, read_secret_file(root, SECRET_FILE)
    )

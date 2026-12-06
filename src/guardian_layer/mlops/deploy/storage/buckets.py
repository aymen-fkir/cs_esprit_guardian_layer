"""triton-models and triton-backup through Supabase Storage, as the deployer user.

The client signs in as a dedicated Supabase Auth user, so every request carries
its JWT and the RLS policies on storage.objects decide what it may do
(infra/supabase/bucket_access.sql): read, insert and update, never delete.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
from storage3.exceptions import StorageApiError
from supabase import ClientOptions, create_client
from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from guardian_layer.mlops.credentials import read_secret_file
from guardian_layer.mlops.deploy.exceptions import BucketError
from guardian_layer.utils.config import SupabaseApiSettings, TritonDeploySettings
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

PASSWORD_FILE = "supabase_deploy_password.txt"


def is_transient(error: BaseException) -> bool:
    """No answer, 429 or 5xx may pass on a retry; a refusal (4xx) never will."""
    if isinstance(error, httpx.TransportError):
        return True
    if isinstance(error, StorageApiError):
        try:
            status = int(error.status)
        except ValueError:
            return False
        return status == 429 or status >= 500
    return False


class SupabaseBuckets:
    def __init__(
        self,
        storage: Any,
        retries: int,
        backoff_s: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.storage = storage  # a signed-in supabase client's .storage
        self.retries = retries
        self.backoff_s = backoff_s
        self.sleep = sleep

    def _call(self, what: str, call: Callable[[], Any]) -> Any:
        attempts = Retrying(
            stop=stop_after_attempt(self.retries + 1),
            wait=wait_exponential(multiplier=self.backoff_s, exp_base=2),
            retry=retry_if_exception(is_transient),
            sleep=self.sleep,
        )
        try:
            return attempts(call)
        except RetryError as error:
            last = error.last_attempt.exception()
            raise BucketError(
                f"{what} failed after {self.retries + 1} attempts: {last!r}"
            ) from last
        except (httpx.HTTPError, StorageApiError) as error:
            raise BucketError(f"{what} failed: {error!r}") from error

    def upload_files(self, bucket: str, prefix: str, files: Sequence[Path]) -> None:
        for path in files:
            key = f"{prefix}{path.name}"
            data = path.read_bytes()
            self._call(
                f"upload {bucket}/{key}",
                lambda key=key, data=data: self.storage.from_(bucket).upload(
                    key, data, {"upsert": "true"}
                ),
            )
        logger.info("Uploaded %d files to %s/%s", len(files), bucket, prefix)

    def download_folder(self, bucket: str, prefix: str, dest: Path) -> list[Path]:
        folder = prefix.rstrip("/")
        entries = self._call(
            f"list {bucket}/{prefix}", lambda: self.storage.from_(bucket).list(folder)
        )
        names = sorted(e["name"] for e in entries if e.get("id"))  # no id: a folder
        if not names:
            raise BucketError(f"nothing under {bucket}/{prefix}")
        written = []
        for name in names:
            data = self._call(
                f"download {bucket}/{prefix}{name}",
                lambda name=name: self.storage.from_(bucket).download(
                    f"{prefix}{name}"
                ),
            )
            (dest / name).write_bytes(data)
            written.append(dest / name)
        logger.info("Downloaded %d files from %s/%s", len(written), bucket, prefix)
        return written


def connect_buckets(
    root: Path,
    api: SupabaseApiSettings,
    settings: TritonDeploySettings,
    backoff_s: float,
) -> SupabaseBuckets:
    """Sign in as the deployer Auth user; its password is a secret file."""
    client = create_client(
        api.url,
        api.publishable_key,
        options=ClientOptions(storage_client_timeout=int(settings.bucket_timeout_s)),
    )
    client.auth.sign_in_with_password(
        {
            "email": settings.supabase_user_email,
            "password": read_secret_file(root, PASSWORD_FILE),
        }
    )
    logger.info("Signed in to Supabase Storage as the deployer user")
    return SupabaseBuckets(client.storage, settings.bucket_retries, backoff_s)

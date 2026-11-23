from typing import Any, Literal

import httpx
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from guardian_layer.opensearch.documents import (
    SetupResult,
    index_template,
    retention_policy,
)
from guardian_layer.opensearch.exceptions import OpenSearchRequestError
from guardian_layer.opensearch.settings import OpenSearchSettings


def is_retryable(error: BaseException) -> bool:
    if isinstance(error, httpx.TransportError):
        return True
    return isinstance(error, OpenSearchRequestError) and (
        error.status_code == 429 or error.status_code >= 500
    )


def build_retrying(max_attempts: int, wait: wait_base | None = None) -> Retrying:
    return Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait or wait_exponential(multiplier=1, max=30),
        retry=retry_if_exception(is_retryable),
        reraise=True,
    )


def send(
    http: httpx.Client, method: str, path: str, missing_ok: bool, **kwargs: Any
) -> httpx.Response:
    """One call, no retry; 404 is returned only when the caller expects it."""
    response = http.request(method, path, **kwargs)
    if response.status_code == 404 and missing_ok:
        return response
    if response.is_error:
        raise OpenSearchRequestError(response.status_code, response.text)
    return response


class LogIndexSetup:
    def __init__(
        self,
        http: httpx.Client,
        settings: OpenSearchSettings,
        wait: wait_base | None = None,
    ) -> None:
        self._http = http
        self._settings = settings
        self._retrying = build_retrying(settings.max_attempts, wait)

    def apply_policy(self) -> SetupResult:
        policy_id = self._settings.policy_id
        path = f"/_plugins/_ism/policies/{policy_id}"
        existing = self._request("GET", path, missing_ok=True)
        params: dict[str, Any] = {}
        action: Literal["created", "updated"] = "created"
        if existing.status_code == 200:
            found = existing.json()
            # optimistic concurrency: ISM refuses to overwrite without these
            params = {
                "if_seq_no": found["_seq_no"],
                "if_primary_term": found["_primary_term"],
            }
            action = "updated"
        body = retention_policy(
            self._settings.retention_days, self._settings.index_pattern
        )
        self._request("PUT", path, json=body, params=params)
        return SetupResult(policy_id, action)

    def apply_template(self) -> SetupResult:
        name = self._settings.template_name
        path = f"/_index_template/{name}"
        existing = self._request("GET", path, missing_ok=True)
        self._request("PUT", path, json=index_template(self._settings.index_pattern))
        action: Literal["created", "updated"] = (
            "updated" if existing.status_code == 200 else "created"
        )
        return SetupResult(name, action)

    def _request(
        self, method: str, path: str, missing_ok: bool = False, **kwargs: Any
    ) -> httpx.Response:
        """One call with retries; 404 is returned only when the caller expects it."""
        return self._retrying(send, self._http, method, path, missing_ok, **kwargs)

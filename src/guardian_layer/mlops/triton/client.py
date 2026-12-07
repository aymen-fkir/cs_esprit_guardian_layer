"""Talk to the validation Triton over its HTTP/REST API (#144).

The model files travel inside the load request, so the exporter needs no folder
shared with Triton. Inference uses the binary tensor extension: JSON cannot
carry NaN, and NaN is how XGBoost marks a missing feature.
"""

import base64
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt
from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception_type,
    retry_if_result,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential,
    wait_fixed,
)

from guardian_layer.mlops.triton.exceptions import (
    RetryableStatusError,
    TritonExportError,
    TritonLoadError,
    TritonUnavailableError,
)
from guardian_layer.mlops.triton.pipeline.model_config import INPUT_NAME, OUTPUT_NAME
from guardian_layer.mlops.triton.schema import ServedModel, TritonErrorResponse
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

HEADER_LENGTH = "Inference-Header-Content-Length"
READY_POLL_S = 0.5


class TritonClient:
    """Load, check, query and unload one model on a Triton server."""

    def __init__(
        self,
        http: httpx.Client,
        retries: int,
        backoff_s: float,
        load_timeout_s: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.http = http
        self.retries = retries
        self.backoff_s = backoff_s
        self.load_timeout_s = load_timeout_s
        self.sleep = sleep

    def load(
        self, model_name: str, config_json: str, files: Mapping[str, bytes]
    ) -> None:
        parameters = {"config": config_json} | {
            f"file:{key}": base64.b64encode(data).decode()
            for key, data in files.items()
        }
        self.request(
            "POST",
            f"/v2/repository/models/{model_name}/load",
            json={"parameters": parameters},
            timeout=self.load_timeout_s,
        )
        logger.info("Triton loaded %s", model_name)

    def wait_ready(self, model_name: str) -> None:
        """Poll until the model answers ready; a server still starting is retried."""
        polling = Retrying(
            stop=stop_after_delay(self.load_timeout_s),
            wait=wait_fixed(READY_POLL_S),
            retry=retry_if_result(is_false)
            | retry_if_exception_type(httpx.TransportError),
            sleep=self.sleep,
        )
        try:
            polling(self.is_ready, model_name)
        except RetryError as error:
            raise TritonLoadError(
                f"{model_name} not ready after {self.load_timeout_s:g} s"
            ) from error

    def is_ready(self, model_name: str) -> bool:
        return self.http.get(f"/v2/models/{model_name}/ready").status_code == 200

    def load_from_repository(self, model_name: str) -> None:
        """Load without a body: Triton re-reads the model's folder (#145)."""
        self.request(
            "POST",
            f"/v2/repository/models/{model_name}/load",
            timeout=self.load_timeout_s,
        )
        logger.info("Triton loaded %s from its repository", model_name)

    def wait_version_ready(self, model_name: str, version: str) -> None:
        """Poll one version's ready endpoint, bounded by time and by attempts.

        The attempt cap keeps a test with a fake sleep off the real clock."""
        attempts = math.ceil(self.load_timeout_s / READY_POLL_S) + 1
        polling = Retrying(
            stop=stop_after_delay(self.load_timeout_s) | stop_after_attempt(attempts),
            wait=wait_fixed(READY_POLL_S),
            retry=retry_if_result(is_false)
            | retry_if_exception_type(httpx.TransportError),
            sleep=self.sleep,
        )
        path = f"/v2/models/{model_name}/versions/{version}/ready"
        try:
            polling(lambda: self.http.get(path).status_code == 200)
        except RetryError as error:
            raise TritonLoadError(
                f"{model_name} v{version} not ready after {self.load_timeout_s:g} s"
            ) from error

    def repository_index(self) -> list[ServedModel]:
        """Every model version Triton knows; a model never loaded has no version."""
        response = self.request("POST", "/v2/repository/index", json={})
        try:
            entries = response.json()
            if not isinstance(entries, list):
                raise TypeError(f"expected a list, got {type(entries).__name__}")
            return [
                ServedModel(str(e["name"]), str(e["version"]), str(e["state"]))
                for e in entries
                if "version" in e
            ]
        except (TypeError, KeyError, ValueError) as error:
            raise TritonLoadError(f"unreadable repository index: {error!r}") from error

    def infer(
        self,
        model_name: str,
        features: npt.NDArray[np.float32],
        max_batch_size: int,
        version: str | None = None,
    ) -> npt.NDArray[np.float32]:
        batches = [
            self.infer_batch(
                model_name, features[start : start + max_batch_size], version
            )
            for start in range(0, len(features), max_batch_size)
        ]
        return np.concatenate(batches)

    def infer_batch(
        self,
        model_name: str,
        features: npt.NDArray[np.float32],
        version: str | None = None,
    ) -> npt.NDArray[np.float32]:
        raw = np.ascontiguousarray(features, dtype="<f4").tobytes()
        header = infer_header(features, len(raw))
        # a given version is asked for by name, so a reload cannot answer instead
        target = model_name if version is None else f"{model_name}/versions/{version}"
        response = self.request(
            "POST",
            f"/v2/models/{target}/infer",
            content=header + raw,
            headers={
                HEADER_LENGTH: str(len(header)),
                "Content-Type": "application/octet-stream",
            },
        )
        return read_infer_output(model_name, response)

    def unload(self, model_name: str) -> None:
        """Never raises: it runs after a possibly failed load, in a `finally`."""
        try:
            self.request("POST", f"/v2/repository/models/{model_name}/unload")
        except TritonExportError as error:
            logger.warning("Could not unload %s: %s", model_name, error)

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Retry transport errors, 429 and 5xx; any other 4xx fails at once."""
        attempts = Retrying(
            stop=stop_after_attempt(self.retries + 1),
            wait=wait_exponential(multiplier=self.backoff_s, exp_base=2),
            retry=retry_if_exception_type((httpx.TransportError, RetryableStatusError)),
            sleep=self.sleep,
        )
        try:
            return attempts(self.send, method, path, **kwargs)
        except RetryError as error:
            last = error.last_attempt.exception()
            reason = f"{type(last).__name__}: {last}"
            raise TritonUnavailableError(
                f"{method} {path} failed after {self.retries + 1} attempts: {reason}"
            ) from last

    def send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """One attempt: 429/5xx are retryable, any other 4xx is a TritonLoadError."""
        response = self.http.request(method, path, **kwargs)
        if response.status_code == 429 or response.is_server_error:
            raise RetryableStatusError(f"HTTP {response.status_code}")
        if response.is_error:
            answer = TritonErrorResponse(response.status_code, response.text)
            raise TritonLoadError(
                f"{method} {path}: HTTP {answer.status_code}: {answer.error}"
            )
        return response


def is_false(value: bool) -> bool:
    return value is False


def infer_header(features: npt.NDArray[np.float32], raw_size: int) -> bytes:
    """The JSON part of a binary-tensor infer request for `features`."""
    return json.dumps(
        {
            "inputs": [
                {
                    "name": INPUT_NAME,
                    "datatype": "FP32",
                    "shape": list(features.shape),
                    "parameters": {"binary_data_size": raw_size},
                }
            ],
            "outputs": [{"name": OUTPUT_NAME, "parameters": {"binary_data": True}}],
        }
    ).encode()


def read_infer_output(
    model_name: str, response: httpx.Response
) -> npt.NDArray[np.float32]:
    """The first output tensor of a binary infer answer."""
    try:
        size = int(response.headers[HEADER_LENGTH])
        output = json.loads(response.content[:size])["outputs"][0]
        end = size + int(output["parameters"]["binary_data_size"])
        data = np.frombuffer(response.content[size:end], dtype="<f4")
        return data.reshape(output["shape"]).astype(np.float32)
    except (KeyError, IndexError, ValueError) as error:
        raise TritonLoadError(
            f"unreadable infer answer from {model_name}: {error!r}"
        ) from error


@contextmanager
def triton_client(
    base_url: str,
    timeout_s: float,
    retries: int,
    backoff_s: float,
    load_timeout_s: float,
) -> Iterator[TritonClient]:
    """A TritonClient whose HTTP connection is closed when the block ends."""
    http = httpx.Client(base_url=base_url, timeout=timeout_s)
    logger.info("Triton client opened for %s", base_url)
    try:
        yield TritonClient(http, retries, backoff_s, load_timeout_s)
    finally:
        http.close()
        logger.info("Triton client closed for %s", base_url)

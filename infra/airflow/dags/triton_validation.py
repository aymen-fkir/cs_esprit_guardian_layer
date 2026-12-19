"""Starts and stops the validation Triton for the triton_export DAG (#144).

The container `triton-validate` is created once at deploy time
(`docker compose -f compose/services/compose.triton-staging.yml create triton-validate`)
After that only its name is used, through Docker's API, so the compose file's name or
location never matters. This file sits next to the DAG because the Airflow
image does not install guardian_layer.
"""

import logging
import time
from collections.abc import Callable

import docker
import httpx
from docker.errors import NotFound
from tenacity import (
    RetryError,
    Retrying,
    retry_if_result,
    stop_after_attempt,
    stop_after_delay,
    wait_fixed,
)

logger = logging.getLogger(__name__)

CREATE_COMMAND = (
    "docker compose -f compose/services/compose.triton-staging.yml "
    "create triton-validate"
)


class TritonContainerMissingError(RuntimeError):
    """The validation container was never created on this Docker host."""


class TritonNotReadyError(RuntimeError):
    """Triton did not answer ready within the timeout."""


class ValidationContainer:
    """Start, wait until ready, and stop one existing Triton container."""

    def __init__(
        self,
        client: docker.DockerClient,
        container_name: str,
        ready_url: str,
        http: httpx.Client,
        ready_timeout_s: float,
        poll_s: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.container_name = container_name
        self.ready_url = ready_url
        self.http = http
        self.ready_timeout_s = ready_timeout_s
        self.poll_s = poll_s
        self.sleep = sleep

    def start(self) -> None:
        # starting a running container is a no-op in Docker
        self.container().start()
        logger.info("Started %s, waiting for %s", self.container_name, self.ready_url)
        try:
            self.wait_until_ready()
        except TritonNotReadyError:
            # a failed setup skips the DAG's teardown, so stop it here
            self.stop()
            raise

    def stop(self) -> None:
        self.container().stop()
        logger.info("Stopped %s", self.container_name)

    def container(self):  # docker.models.containers.Container
        try:
            return self.client.containers.get(self.container_name)
        except NotFound as error:
            raise TritonContainerMissingError(
                f"container {self.container_name} does not exist; create it once "
                f"with: {CREATE_COMMAND}"
            ) from error

    def wait_until_ready(self) -> None:
        """Poll the ready URL; a refused connection just means not ready yet."""
        polling = Retrying(
            # the attempt cap gives the same bound when sleep is faked in tests
            stop=stop_after_delay(self.ready_timeout_s)
            | stop_after_attempt(int(self.ready_timeout_s / self.poll_s) + 1),
            wait=wait_fixed(self.poll_s),
            retry=retry_if_result(is_false),
            sleep=self.sleep,
        )
        try:
            polling(self.is_ready)
        except RetryError as error:
            raise TritonNotReadyError(
                f"{self.container_name} not ready at {self.ready_url} after "
                f"{self.ready_timeout_s:.0f} s"
            ) from error
        logger.info(
            "%s ready after %d polls",
            self.container_name,
            polling.statistics["attempt_number"],
        )

    def is_ready(self) -> bool:
        try:
            return self.http.get(self.ready_url).status_code == httpx.codes.OK
        except httpx.HTTPError:
            return False


def is_false(value: bool) -> bool:
    return value is False

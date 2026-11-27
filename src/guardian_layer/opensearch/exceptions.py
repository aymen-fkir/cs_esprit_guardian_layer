class OpenSearchSetupError(Exception):
    """Base of every failure while applying the log retention setup."""


class OpenSearchRequestError(OpenSearchSetupError):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"OpenSearch answered {status_code}: {body}")
        self.status_code = status_code
        self.body = body


class MissingSecretError(OpenSearchSetupError):
    """A secret file is missing or empty."""

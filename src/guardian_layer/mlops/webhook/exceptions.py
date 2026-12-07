"""Errors of the webhook receiver (#145)."""


class WebhookError(RuntimeError):
    """Base of the receiver's errors."""


class AirflowUnavailableError(WebhookError):
    """No answer, a timeout or a 5xx: answered 503 so MLflow retries."""


class AirflowRejectedError(WebhookError):
    """Any other 4xx (bad login, unknown DAG): answered 500 and logged."""

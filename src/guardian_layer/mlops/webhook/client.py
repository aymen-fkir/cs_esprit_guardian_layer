"""Start a DAG run through Airflow 2's REST API; one attempt, MLflow retries."""

import httpx

from guardian_layer.mlops.webhook.exceptions import (
    AirflowRejectedError,
    AirflowUnavailableError,
)
from guardian_layer.mlops.webhook.utils.schema import TriggerOutcome


class AirflowClient:
    def __init__(self, http: httpx.Client, dag_id: str) -> None:
        self.http = http  # base_url, basic auth and timeout already set
        self.dag_id = dag_id

    def trigger_dag_run(self, run_id: str, conf: dict[str, str]) -> TriggerOutcome:
        try:
            response = self.http.post(
                f"/api/v1/dags/{self.dag_id}/dagRuns",
                json={"dag_run_id": run_id, "conf": conf},
            )
        except httpx.TransportError as error:  # timeouts included
            raise AirflowUnavailableError(
                f"Airflow did not answer: {error!r}"
            ) from error
        status = response.status_code
        if status == 409:
            return TriggerOutcome.ALREADY_STARTED
        if status >= 500:
            raise AirflowUnavailableError(f"Airflow answered {status}")
        if response.is_success:
            return TriggerOutcome.STARTED
        raise AirflowRejectedError(
            f"Airflow refused {run_id}: {status} {response.text[:200]}"
        )

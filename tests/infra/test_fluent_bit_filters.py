"""Fluent Bit's filters enrich, route, redact and copy records (runs the real image)."""

import json
from typing import Any

import pytest
from fluent_bit_runner import (
    NOW,
    docker_available,
    docker_line,
    es_records,
    opensearch_records,
    run_fluent_bit,
)

pytestmark = pytest.mark.skipif(not docker_available(), reason="Docker not running")

EXPECTED_GROUPS = {
    "kafka-1": "kafka",
    "kafka-2": "kafka",
    "kafka-3": "kafka",
    "kafka-init": "kafka",
    "kafka-ui": "kafka",
    "jobmanager": "flink",
    "taskmanager": "flink",
    "job-submitter": "flink",
    "action-taker": "guardian",
    "device-metadata-producer": "guardian",
    "postgres": "other",
    "grafana": "other",
    "grafana-postgres-init": "other",
    "grafana-elasticsearch-init": "other",
    "elasticsearch": "other",
    "vault-agent": "other",
    "airflow-scheduler": "airflow",
    "mlflow": "mlflow",
    "triton": "triton",
}


def test_every_compose_service_has_an_expected_group(compose: dict[str, Any]) -> None:
    assert set(compose["services"]) - {"fluent-bit"} <= EXPECTED_GROUPS.keys()


def test_routes_each_service_to_its_daily_index(tmp_path) -> None:
    out = run_fluent_bit(
        [docker_line(svc, "hi") for svc in EXPECTED_GROUPS], {}, tmp_path
    )
    got = {r["service"]: r["index_prefix"] for r in out if r.get("index_prefix")}
    assert got == {svc: f"logs-{g}" for svc, g in EXPECTED_GROUPS.items()}


def test_record_carries_metadata(tmp_path) -> None:
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", "boom ERROR x")], {}, tmp_path)
    )
    assert r["service"] == "action-taker" and r["container_name"] == "action-taker"
    assert r["environment"] == "dev" and r["level"] == "ERROR"
    assert r["message"] == "boom ERROR x" and r["index_group"] == "guardian"
    assert "@timestamp" in r and "timestamp" not in r and "attrs" not in r
    assert "log" not in r and "stream" not in r and "time" not in r


def test_timestamp_is_the_docker_time_in_utc(tmp_path) -> None:
    line = docker_line(
        "action-taker", json.dumps({"time": "1999-01-01", "message": "m"})
    )
    (r,) = opensearch_records(run_fluent_bit([line], {}, tmp_path))
    assert r["@timestamp"].startswith(NOW[:19]) and r["@timestamp"].endswith("Z")


def test_json_line_fields_are_merged(tmp_path) -> None:
    line = docker_line(
        "action-taker",
        json.dumps({"level": "warning", "message": "m", "sensor_id": "s1"}),
    )
    (r,) = opensearch_records(run_fluent_bit([line], {}, tmp_path))
    assert r["level"] == "WARNING" and r["message"] == "m" and r["sensor_id"] == "s1"


def test_app_json_cannot_overwrite_metadata(tmp_path) -> None:
    line = docker_line(
        "action-taker",
        json.dumps({"service": "evil", "level": "loud", "@timestamp": "x"}),
    )
    (r,) = opensearch_records(run_fluent_bit([line], {}, tmp_path))
    assert (
        r["service"] == "action-taker"
        and r["level"] == "INFO"
        and r["@timestamp"] != "x"
    )


def test_app_json_attrs_cannot_reroute_or_undrop(tmp_path) -> None:
    fake = {
        "tag": "evil",
        "com.docker.compose.service": "kafka-1",
        "com.docker.compose.project": "root",
    }
    payload = json.dumps({"message": "m", "attrs": fake, "log_path": "x"})
    lines = [
        docker_line("action-taker", payload),
        docker_line("web", payload, project="other"),
    ]
    (r,) = opensearch_records(run_fluent_bit(lines, {}, tmp_path))
    assert (r["service"], r["container_name"], r["index_prefix"]) == (
        "action-taker",
        "action-taker",
        "logs-guardian",
    )


def test_each_line_of_a_stack_trace_keeps_its_service(tmp_path) -> None:
    lines = [
        docker_line("taskmanager", t)
        for t in ("java.lang.IllegalStateException: x", "\tat a.B.c(B.java:1)")
    ]
    out = opensearch_records(run_fluent_bit(lines, {}, tmp_path))
    assert [(r["service"], r["index_prefix"]) for r in out] == [
        ("taskmanager", "logs-flink")
    ] * 2


def test_drops_fluent_bit_foreign_projects_and_unlabelled_lines(tmp_path) -> None:
    lines = [
        docker_line("fluent-bit", "x"),
        docker_line("web", "x", project="other"),
        {"log": "x\n", "time": NOW},
    ]
    assert opensearch_records(run_fluent_bit(lines, {}, tmp_path)) == []


def test_airflow_task_log_path_gives_dag_and_run(tmp_path) -> None:
    path = (
        "dag_id=train_short_models/run_id=scheduled__2026-11-23T00:00:00+00:00"
        "/task_id=build_dataset/attempt=2.log"
    )
    (r,) = opensearch_records(run_fluent_bit([], {path: "Traceback: boom\n"}, tmp_path))
    assert (r["dag_id"], r["task_id"], r["try_number"], r["index_prefix"]) == (
        "train_short_models",
        "build_dataset",
        2,
        "logs-airflow",
    )
    assert r["run_id"] == "scheduled__2026-11-23T00:00:00+00:00"
    assert r["service"] == "airflow-task" and r["message"] == "Traceback: boom"
    assert "@timestamp" in r and "log_path" not in r


def test_airflow_mapped_task_path_is_parsed(tmp_path) -> None:
    path = "dag_id=d/run_id=manual__x/task_id=t/map_index=3/attempt=1.log"
    (r,) = opensearch_records(run_fluent_bit([], {path: "hello\n"}, tmp_path))
    assert (r["dag_id"], r["run_id"], r["task_id"], r["try_number"]) == (
        "d",
        "manual__x",
        "t",
        1,
    )


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer eyJhbGciOi.abcdefghijk.lmnopqrstuv",
        "password=hunter2-139",
        'sasl password="hunter2-139"',
        "PASSWORD: hunter2-139",
        "postgresql://guardian:hunter2-139@postgres:5432/db",
        "token eyJhbGciOiJIUzI1.abcdefghijkl.lmnopqrstuvw sent",
    ],
)
def test_redacts_secrets_in_message(tmp_path, text) -> None:
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", text)], {}, tmp_path)
    )
    assert "hunter2-139" not in json.dumps(r) and "abcdefghijk" not in json.dumps(r)


def test_redacts_secrets_in_nested_string_fields(tmp_path) -> None:
    payload = {
        "message": "cfg",
        "kafka": {"sasl.jaas.config": 'x password="hunter2-139";'},
        "api_key": "k-139",
    }
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", json.dumps(payload))], {}, tmp_path)
    )
    assert "hunter2-139" not in json.dumps(r) and "k-139" not in json.dumps(r)
    assert r["api_key"] == "[REDACTED]"


def test_elasticsearch_copy_keeps_four_fields(tmp_path) -> None:
    (r,) = es_records(
        run_fluent_bit([docker_line("action-taker", "hello")], {}, tmp_path)
    )
    assert (
        set(r) == {"@timestamp", "level", "logger", "message"}
        and r["logger"] == "action-taker"
    )

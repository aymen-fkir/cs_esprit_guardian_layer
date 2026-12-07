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

# fake credentials, built at runtime so secret scanners don't flag these fixtures
FAKE = "-".join(["not", "a", "real", "value"])
JWT = ".".join(["eyJhbGciOi", "a" * 11, "b" * 11])
OPAQUE = "c" * 12 + "123"

EXPECTED_GROUPS = {
    "kafka-1": "kafka",
    "kafka-2": "kafka",
    "kafka-3": "kafka",
    "kafka-init": "kafka",
    "kafka-ui": "kafka",
    "jobmanager": "flink",
    "taskmanager": "flink",
    "job-submitter": "flink",
    "raw-ingestor-submitter": "flink",
    "static-check-submitter": "flink",
    "action-taker": "guardian",
    "device-metadata-producer": "guardian",
    "postgres": "other",
    "influxdb": "other",
    "grafana": "other",
    "grafana-postgres-init": "other",
    "grafana-elasticsearch-init": "other",
    "elasticsearch": "other",
    "vault-agent": "other",
    "airflow-scheduler": "airflow",
    "mlflow": "mlflow",
    "mlflow-users-init": "mlflow",
    "mlflow-webhook-receiver": "mlflow",
    "mlflow-webhook-init": "mlflow",
    "triton": "triton",
    "triton-validate": "triton",
    "triton-staging": "triton",
    "triton-repository-init": "triton",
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


SPOOFED_META = {
    "_fb_service": "kafka-1",
    "_fb_project": "root",
    "_fb_container": "evil",
    "_fb_time": "1999-01-01T00:00:00Z",
    "message": "m",
}


def test_app_json_private_keys_cannot_undrop_an_unlabelled_line(tmp_path) -> None:
    line = {"log": json.dumps(SPOOFED_META) + "\n", "time": NOW}
    assert run_fluent_bit([line], {}, tmp_path) == []


def test_app_json_private_keys_cannot_reroute_a_labelled_line(tmp_path) -> None:
    line = docker_line("action-taker", json.dumps(SPOOFED_META))
    out = run_fluent_bit([line], {}, tmp_path)
    (r,) = opensearch_records(out)
    (es,) = es_records(out)
    assert (r["service"], r["container_name"], r["index_prefix"]) == (
        "action-taker",
        "action-taker",
        "logs-guardian",
    )
    assert r["@timestamp"] == NOW and es["logger"] == "action-taker"


def test_app_json_cannot_name_the_container_when_attrs_lack_a_tag(tmp_path) -> None:
    line = docker_line("action-taker", json.dumps(SPOOFED_META))
    del line["attrs"]["tag"]
    out = run_fluent_bit([line], {}, tmp_path)
    (r,) = opensearch_records(out)
    (es,) = es_records(out)
    assert r["container_name"] == "action-taker" and es["logger"] == "action-taker"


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
        f"Authorization: Bearer {JWT}",
        f"password={FAKE}",
        f'sasl password="{FAKE}"',
        f"PASSWORD: {FAKE}",
        f"postgresql://guardian:{FAKE}@postgres:5432/db",
        f"token {JWT} sent",
    ],
)
def test_redacts_secrets_in_message(tmp_path, text) -> None:
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", text)], {}, tmp_path)
    )
    assert FAKE not in json.dumps(r) and JWT.split(".")[1] not in json.dumps(r)


def test_redacts_secrets_in_nested_string_fields(tmp_path) -> None:
    payload = {
        "message": "cfg",
        "kafka": {"sasl.jaas.config": f'x password="{FAKE}";'},
        "api_key": "k-139",
    }
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", json.dumps(payload))], {}, tmp_path)
    )
    assert FAKE not in json.dumps(r) and "k-139" not in json.dumps(r)
    assert r["api_key"] == "[REDACTED]"


def test_elasticsearch_copy_keeps_four_fields(tmp_path) -> None:
    (r,) = es_records(
        run_fluent_bit([docker_line("action-taker", "hello")], {}, tmp_path)
    )
    assert (
        set(r) == {"@timestamp", "level", "logger", "message"}
        and r["logger"] == "action-taker"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "m", "password": {"value": FAKE}},
        {"message": "m", "tokens": [FAKE]},
        {"message": "m", "pin_password": 424242},
    ],
)
def test_secret_keys_are_redacted_whatever_the_value_type(tmp_path, payload) -> None:
    line = docker_line("action-taker", json.dumps(payload))
    (r,) = opensearch_records(run_fluent_bit([line], {}, tmp_path))
    dumped = json.dumps(r)
    assert FAKE not in dumped and "424242" not in dumped


@pytest.mark.parametrize(
    "text",
    [
        f"cfg {{'password': '{FAKE}'}}",
        f'cfg {{"password": "{FAKE}"}}',
        f'password="{FAKE} tail-G" next',
        f"api_key={FAKE}",
        f"secret={FAKE}",
        f"token={FAKE}",
        f"pwd={FAKE}",
        f"passwd={FAKE}",
        f"{{'api_key': '{FAKE}', 'secret': \"{FAKE}\"}}",
        f"GET /x?token={FAKE}&page=1",
    ],
)
def test_redacts_secret_key_values_in_message_text(tmp_path, text) -> None:
    out = run_fluent_bit([docker_line("action-taker", text)], {}, tmp_path)
    assert len(opensearch_records(out)) == 1 and len(es_records(out)) == 1
    dumped = json.dumps(out)
    assert FAKE not in dumped and "tail-G" not in dumped


def nested_json(depth: int) -> str:
    return '{"a": ' + "[" * depth + "]" * depth + "}"


def assert_enriched(r: dict[str, Any]) -> None:
    assert (r["service"], r["index_prefix"], r["environment"]) == (
        "action-taker",
        "logs-guardian",
        "dev",
    )
    assert r["level"] == "INFO" and "attrs" not in r and "log" not in r


def test_deeply_nested_json_is_plain_text_and_spares_its_neighbours(tmp_path) -> None:
    deep = nested_json(5000)
    lines = [docker_line("action-taker", deep), docker_line("action-taker", "after")]
    out = run_fluent_bit(lines, {}, tmp_path)
    records = opensearch_records(out)
    assert [r["message"] for r in records] == [deep, "after"]
    for r in records:
        assert_enriched(r)
    assert len(es_records(out)) == 2


@pytest.mark.parametrize("escape", [r"\u-001", r"\u 041"])
def test_bad_unicode_escape_is_plain_text(tmp_path, escape) -> None:
    text = '{"message": "x' + escape + '"}'
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", text)], {}, tmp_path)
    )
    assert_enriched(r)
    assert r["message"] == text


def test_deeply_nested_json_from_a_foreign_project_is_still_dropped(tmp_path) -> None:
    lines = [
        docker_line("web", nested_json(5000), project="other"),
        docker_line("action-taker", "after"),
    ]
    (r,) = opensearch_records(run_fluent_bit(lines, {}, tmp_path))
    assert_enriched(r)
    assert r["message"] == "after"


def test_lines_written_before_fluent_bit_starts_are_shipped(tmp_path) -> None:
    # the runner writes every fixture before starting Fluent Bit: a cold start
    lines = [docker_line("postgres", f"boot {i}") for i in range(3)]
    out = opensearch_records(run_fluent_bit(lines, {}, tmp_path))
    assert [r["message"] for r in out] == ["boot 0", "boot 1", "boot 2"]


@pytest.mark.parametrize(
    "text",
    [
        "guardian_layer.opensearch.local_init",
        "connecting to broker-cluster.internal-region.example-company:9094",
    ],
)
def test_dotted_names_that_are_not_tokens_are_kept(tmp_path, text) -> None:
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", text)], {}, tmp_path)
    )
    assert r["message"] == text


def test_bearer_scheme_is_matched_in_any_case(tmp_path) -> None:
    text = f"Authorization: BEARER {OPAQUE}"
    (r,) = opensearch_records(
        run_fluent_bit([docker_line("action-taker", text)], {}, tmp_path)
    )
    assert OPAQUE not in json.dumps(r)

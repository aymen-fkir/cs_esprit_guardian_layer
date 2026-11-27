from guardian_layer.opensearch.documents import index_template, retention_policy


def test_policy_deletes_after_retention_and_auto_attaches() -> None:
    p = retention_policy(14, "logs-*")["policy"]
    assert p["states"][0]["transitions"][0]["conditions"]["min_index_age"] == "14d"
    assert p["states"][1]["actions"] == [{"delete": {}}]
    assert p["ism_template"][0]["index_patterns"] == ["logs-*"]


def test_template_uses_one_shard_and_no_replica() -> None:
    settings = index_template("logs-*")["template"]["settings"]
    assert settings == {"number_of_shards": 1, "number_of_replicas": 0}


def test_template_maps_the_metadata_fields() -> None:
    props = index_template("logs-*")["template"]["mappings"]["properties"]
    assert props["@timestamp"]["type"] == "date"
    assert props["try_number"]["type"] == "integer"
    assert props["message"]["type"] == "text"
    keywords = (
        "service",
        "container_name",
        "environment",
        "level",
        "index_group",
        "dag_id",
        "task_id",
        "run_id",
    )
    assert all(props[k]["type"] == "keyword" for k in keywords)

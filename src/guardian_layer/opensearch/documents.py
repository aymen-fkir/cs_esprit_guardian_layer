from dataclasses import dataclass
from typing import Any, Literal

KEYWORD_FIELDS = (
    "service",
    "container_name",
    "environment",
    "level",
    "index_group",
    "dag_id",
    "task_id",
    "run_id",
)


@dataclass(frozen=True, slots=True)
class SetupResult:
    name: str
    action: Literal["created", "updated"]


def retention_policy(retention_days: int, index_pattern: str) -> dict[str, Any]:
    """ISM policy: hot, then delete once the index is old enough."""
    return {
        "policy": {
            "description": f"delete log indices after {retention_days} days",
            "default_state": "hot",
            "states": [
                {
                    "name": "hot",
                    "actions": [],
                    "transitions": [
                        {
                            "state_name": "delete",
                            "conditions": {"min_index_age": f"{retention_days}d"},
                        }
                    ],
                },
                {"name": "delete", "actions": [{"delete": {}}], "transitions": []},
            ],
            # auto-attaches the policy to every new index matching the pattern
            "ism_template": [{"index_patterns": [index_pattern], "priority": 100}],
        }
    }


def index_template(index_pattern: str) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "@timestamp": {"type": "date"},
        "try_number": {"type": "integer"},
        "message": {"type": "text"},
    }
    properties.update({name: {"type": "keyword"} for name in KEYWORD_FIELDS})
    return {
        "index_patterns": [index_pattern],
        "template": {
            # the Aiven service is a single node: a replica could never be placed,
            # and each extra shard costs heap on a small plan
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {"properties": properties},
        },
    }

"""Tests for the InfluxDB default telemetry dashboard and its Compose provisioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

MONITORING_FILE = "compose/services/compose.monitoring.yml"
TEMPLATE_FILE = "infra/influxdb/dashboards/guardian-telemetry.yml"
SCRIPT_FILE = "scripts/provision-influxdb-dashboard.sh"


def test_influxdb_dashboard_template_schema_and_layout(root: Path) -> None:
    doc = yaml.safe_load((root / TEMPLATE_FILE).read_text(encoding="utf-8"))
    assert doc["apiVersion"] == "influxdata.com/v2alpha1"
    assert doc["kind"] == "Dashboard"
    assert doc["metadata"]["name"] == "guardian-telemetry"

    charts: list[dict[str, Any]] = doc["spec"]["charts"]
    assert len(charts) >= 6

    occupied: set[tuple[int, int]] = set()
    for chart in charts:
        assert chart["kind"] in {"Single_Stat", "Xy", "Table", "Markdown"}
        x, y, w, h = chart["xPos"], chart["yPos"], chart["width"], chart["height"]
        assert 0 <= x and x + w <= 12, f"{chart['name']} exceeds 12-column grid"
        assert y >= 0 and h > 0
        for cx in range(x, x + w):
            for cy in range(y, y + h):
                assert (cx, cy) not in occupied, (
                    f"Overlapping dashboard cell at ({cx}, {cy}) in {chart['name']}"
                )
                occupied.add((cx, cy))

        queries = chart.get("queries", [])
        assert queries, f"Chart {chart['name']} has no Flux queries"
        for q in queries:
            flux = q["query"]
            assert 'from(bucket: "telemetry")' in flux
            assert "v.timeRangeStart" in flux
            assert "v.timeRangeStop" in flux
            assert 'r._measurement == "sensor_reading"' in flux


def test_influxdb_dashboard_init_service_wiring(root: Path) -> None:
    compose = yaml.safe_load((root / MONITORING_FILE).read_text(encoding="utf-8"))
    init = compose["services"]["influxdb-dashboard-init"]
    assert init["image"] == compose["services"]["influxdb"]["image"]
    assert init["restart"] == "no"
    assert init["depends_on"]["influxdb"]["condition"] == "service_healthy"
    assert init["secrets"] == ["influxdb_token"]
    assert init["environment"]["INFLUXDB_TOKEN_FILE"] == "/run/secrets/influxdb_token"
    assert "../../infra/influxdb/dashboards:/templates:ro" in init["volumes"]
    assert (
        "../../scripts/provision-influxdb-dashboard.sh:"
        "/scripts/provision-influxdb-dashboard.sh:ro" in init["volumes"]
    )


def test_provision_script_uses_unix_line_endings(root: Path) -> None:
    data = (root / SCRIPT_FILE).read_bytes()
    assert b"\r\n" not in data
    text = data.decode("utf-8")
    assert "influx stacks" in text
    assert "influx apply" in text

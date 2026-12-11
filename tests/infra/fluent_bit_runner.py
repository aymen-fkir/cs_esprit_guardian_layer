"""Run the real Fluent Bit image on infra/fluent-bit/test/test.conf against fixtures."""

import io
import json
import os
import subprocess
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from guardian_layer.utils.helpers import find_project_root

NOW = "2026-11-23T10:00:00.123456789Z"
SENTINEL = "fluent-bit-runner-sentinel-139"
TIMEOUT_S = 30.0
STABLE_S = 2.0
POLL_S = 0.5


def docker_available() -> bool:
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def repo_root() -> Path:
    found = find_project_root()
    assert found is not None
    return found


def fluent_bit_image() -> str:
    compose = repo_root() / "compose/services/compose.monitoring.yml"
    raw = yaml.safe_load(compose.read_text(encoding="utf-8"))
    return raw["services"]["fluent-bit"]["image"]


def docker_line(service: str, text: str, project: str = "root") -> dict[str, Any]:
    return {
        "log": text + "\n",
        "stream": "stdout",
        "time": NOW,
        "attrs": {
            "tag": service,
            "com.docker.compose.service": service,
            "com.docker.compose.project": project,
        },
    }


def add_tar_file(tar: tarfile.TarFile, name: str, text: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def add_tar_dir(tar: tarfile.TarFile, name: str) -> None:
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE
    info.mode = 0o755
    tar.addfile(info)


def fixtures_tar(lines: list[dict[str, Any]], airflow_files: dict[str, str]) -> bytes:
    """Fixtures at the production input paths, written before Fluent Bit starts.

    A tar because Airflow run_ids hold ':', which Windows paths cannot.
    """
    by_container: dict[str, list[str]] = {}
    # The sentinel proves Fluent Bit read and flushed the files, so an
    # expected-empty result cannot pass just because it had not started yet.
    for line in [*lines, docker_line("zz-sentinel", SENTINEL)]:
        name = line.get("attrs", {}).get("tag", "unlabelled")
        by_container.setdefault(name, []).append(json.dumps(line))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, rows in by_container.items():
            path = f"var/lib/docker/containers/{name}/{name}-json.log"
            add_tar_file(tar, path, "\n".join(rows) + "\n")
        for rel, text in airflow_files.items():
            add_tar_file(tar, f"airflow-logs/{rel}", text)
        # the production inputs keep their tail DBs here (a volume in compose)
        add_tar_dir(tar, "fluent-bit/state")
    return buf.getvalue()


def read_records(out: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(out.glob("*.jsonl")):
        text = path.read_text(encoding="utf-8")
        # Only complete lines: the last one may still be being written.
        for row in text.splitlines(keepends=True):
            if row.endswith("\n") and row.strip():
                records.append(json.loads(row))
    return records


def wait_for_records(out: Path) -> list[dict[str, Any]]:
    deadline = time.monotonic() + TIMEOUT_S
    last_count, stable_since = -1, time.monotonic()
    while time.monotonic() < deadline:
        records = read_records(out)
        seen_sentinel = any(SENTINEL in json.dumps(r) for r in records)
        if len(records) != last_count:
            last_count, stable_since = len(records), time.monotonic()
        elif seen_sentinel and time.monotonic() - stable_since >= STABLE_S:
            return records
        time.sleep(POLL_S)
    raise TimeoutError(f"Fluent Bit output not stable after {TIMEOUT_S}s")


def docker(args: list[str], stdin: bytes | None = None) -> str:
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    done = subprocess.run(
        ["docker", *args], input=stdin, capture_output=True, env=env, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {done.stderr.decode()}")
    return done.stdout.decode()


def run_fluent_bit(
    lines: list[dict[str, Any]], airflow_files: dict[str, str], tmp: Path
) -> list[dict[str, Any]]:
    """Records written for the fixtures, each with its `_tag`, minus the sentinel."""
    out = tmp / "out"
    out.mkdir()
    name = f"fluent-bit-test-{uuid.uuid4().hex[:12]}"
    conf = (repo_root() / "infra/fluent-bit").as_posix()
    docker(
        [
            "create",
            "--name",
            name,
            "-e",
            "GUARDIAN_COMPOSE_PROJECT=root",
            "-e",
            "GUARDIAN_ENVIRONMENT=dev",
            "-v",
            f"{conf}:/fluent-bit/etc:ro",
            "-v",
            f"{out.as_posix()}:/out",
            fluent_bit_image(),
            "-c",
            "/fluent-bit/etc/test/test.conf",
        ]
    )
    try:
        docker(["cp", "-", f"{name}:/"], stdin=fixtures_tar(lines, airflow_files))
        docker(["start", name])
        records = wait_for_records(out)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    return [r for r in records if SENTINEL not in json.dumps(r)]


def split_by_tag(
    records: list[dict[str, Any]], prefixes: tuple[str, ...]
) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in r.items() if k != "_tag"}
        for r in records
        if str(r.get("_tag", "")).startswith(prefixes)
    ]


def opensearch_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return split_by_tag(records, ("docker.", "airflow."))


def es_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return split_by_tag(records, ("es.",))

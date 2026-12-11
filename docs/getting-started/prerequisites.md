# Prerequisites

## Host requirements

| Requirement | Version / notes |
|---|---|
| Operating system | Linux (Ubuntu 22.04/24.04, Debian 12, Fedora), macOS 13+ with Docker Desktop, or Windows via WSL2 with Ubuntu |
| Python | 3.12+ (tested on 3.12.3); `.python-version` pins the interpreter |
| `uv` | 0.12.20+ — `curl -LsSf https://astral.sh/uv/install.sh | sh` |
| Docker Engine | 24.0+ |
| Docker Compose | v2.20+ |
| OpenSSL | for generating 32-byte hexadecimal secrets |
| Git | cloning and version control |
| `make` / `jq` | convenient for some scripts |

Optional tools for the production deployment (see [`RUN_DEPLOYMENT.md`](../RUN_DEPLOYMENT.md)):
`terraform` ≥1.5.0, `ansible-playbook`, the `openstack` CLI, `openssl`, `jq`, `docker`.

## Python environment

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. Groups:

| Group | Contents |
|---|---|
| default | numpy, cryptography, httpx, psycopg, pywavelets, pydantic, SQLAlchemy, xgboost-cpu, pydantic-settings, hvac, apache-flink, fastmcp, influxdb-client, urllib3, confluent-kafka, tenacity, alembic, pyarrow, boto3, polars |
| `dev` | pytest (+ plugins), ruff, mypy, basedpyright, pre-commit, commitizen, mlflow, supabase, fastapi, uvicorn, scikit-learn, ipython |
| `research` | ipykernel, matplotlib, nbclient, pandas, psutil, threadpoolctl |
| `training` | fastapi, ipykernel, matplotlib, mlflow, nbclient, scikit-learn, supabase, uvicorn |

Create the environment with `uv sync` (all commands in these docs are run as `uv run …`).

## Docker network

All Compose stacks join an external network that must be created once:

```bash
docker network create shared-backend
```

## Secret files overview

Nothing starts without the secret files under `secrets/` and `vault/secrets/`. Generation is
covered in [Secrets and Vault](secrets-and-vault.md); the full list of variables is in
[Configuration reference](../reference/configuration-reference.md).

> [!IMPORTANT]
> `secrets/` and `vault/secrets/` are git-ignored. Never commit plaintext credentials. If a
> PostgreSQL volume already exists, changing `secrets/postgres_password.txt` will not change the
> database password until the volume is recreated or the role is altered manually.

## Verify your setup

```bash
uv --version
python --version
docker compose version
openssl version
```

## Where to go next

[Local setup](local-setup.md) · [Configuration](configuration.md) ·
[Run modes](run-modes.md) · [Test suite](../testing/test-suite.md)

# cs_esprit_guardian_layer

## Database (Postgres)

`docker-compose.yml` runs Postgres 16. Set it up once:

```bash
cp .env.example .env
# edit .env and set POSTGRES_PASSWORD, e.g. with: openssl rand -hex 16
docker compose up -d postgres
```

Until `.env` has a password, **every** `docker compose` command fails (also kafka-only ones such as `docker compose up kafka`), because Compose reads the whole file first.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `POSTGRES_PASSWORD` | yes | none | password of the database user; an unset or empty value stops Compose with an error |
| `POSTGRES_USER` | no | `guardian` | database user |
| `POSTGRES_DB` | no | `guardian` | database name |

Postgres reads these only when the `postgres_data` volume is empty (first start). Changing them in `.env` later does not change an existing database; run `docker compose down -v` (this deletes the data) or change the user in `psql` with `ALTER USER`.

Data lives in the `postgres_data` volume, so it survives `docker compose down`; `docker compose down -v` deletes it. Postgres listens on `127.0.0.1:5432` only.

The app reads `GUARDIAN_DATABASE_URL`:

- from the host: `postgresql+psycopg://guardian:<POSTGRES_PASSWORD>@127.0.0.1:5432/guardian`
- from another Compose service: `postgresql+psycopg://guardian:<POSTGRES_PASSWORD>@postgres:5432/guardian`

Use a password of letters and digits (as `openssl rand -hex 16` gives), or percent-encode it in the URL: characters such as `@ / : # ? %` break it.

### Making a service wait for Postgres

Postgres has a healthcheck (`pg_isready`). A service that needs the database adds one line, and Compose then starts it only once Postgres is healthy:

```yaml
services:
  my-service:
    <<: *wait-for-postgres
```

A service that already has its own `depends_on` must list postgres there itself, because the merge key does not combine the two. Use the mapping form, since the list form (`- kafka`) cannot carry a condition:

```yaml
    depends_on:
      kafka:
        condition: service_started
      postgres:
        condition: service_healthy
```

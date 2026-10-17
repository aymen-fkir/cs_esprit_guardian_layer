# Vault in Docker — 3 Departments + Admin (Ubuntu 26)

This folder is a runnable version of the Vault setup described in the
"Vault Security Architecture — 3 Departments + Admin" doc: HashiCorp Vault
running in Docker, with 3 read-only department identities (A/B/C), each
scoped to its own Transit signing/decryption key, an Admin identity with
write access, TLS on the listener, audit logging, and a 2-of-5 Shamir
unseal quorum.

This version targets a real Ubuntu 26 machine/VM running Docker Engine
natively (not Docker Desktop on Windows) — ports are back on the Vault
standard 8200/8201, and the setup uses the real `openssl`, `vault`, and
`jq` binaries installed directly on the box instead of throwaway
containers or `docker compose exec` workarounds.

## Layout

```
vault-project/
├── config/vault-config.hcl   Vault server config (TLS listener, file storage)
├── policies/                 One HCL policy per identity (read-only x3, admin)
├── tls/                      Generated cert/key (gitignored, not committed)
├── data/                     Vault's persistent storage (gitignored)
├── docker-compose.yml        The vault and vault-api service definitions
├── vault-api/                Key-access API (Flask + gunicorn), tests
├── scripts/seed-mock-rsa.sh  Creates mock RSA key pairs in Vault KV for tests
├── generate-tls.sh           Makes a self-signed cert for the listener
├── bootstrap.sh              One-time setup: Transit keys, policies, AppRoles, audit
├── secrets/vault-api/        vault-api credentials (gitignored, created by bootstrap)
└── init-output.json          Created on first init — unseal keys + root token (gitignored, delete after distributing)
```

## 0. One-time machine setup

Run this once on a fresh Ubuntu 26 box. It installs Docker Engine (not
Docker Desktop — this is the real native engine, which is what you want on
a Linux VM), the Vault CLI, and `jq`.

```bash
# Docker Engine, straight from Docker's official apt repo
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin

# Let your user run docker without sudo (log out/in, or `newgrp docker`, after this)
sudo usermod -aG docker "$USER"

# HashiCorp's own apt repo, for the vault CLI
curl -fsSL https://apt.releases.hashicorp.com/gpg | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com $(lsb_release -cs) main" | \
  sudo tee /etc/apt/sources.list.d/hashicorp.list

sudo apt-get update
sudo apt-get install -y vault jq openssl
```

Log out and back in (or run `newgrp docker`) so your shell picks up the
`docker` group membership, then confirm:

```bash
docker --version
docker compose version
vault --version
jq --version
```

## 1. First-time setup

1. **Make the scripts executable** (permissions don't survive a zip/transfer):
   ```bash
   chmod +x generate-tls.sh bootstrap.sh
   ```

2. **Generate a TLS cert** (self-signed, fine for this lab setup — uses the
   real `openssl` you just installed, no throwaway container needed):
   ```bash
   ./generate-tls.sh
   ```

3. **Start the container:**
   ```bash
   docker compose up -d
   docker compose logs -f vault   # watch it come up, Ctrl+C once it's listening
   ```
   Look for `Vault server started!` in the logs. If you instead see
   `address already in use`, see Troubleshooting below — but on a native
   Linux box this is far less likely than it was under Docker Desktop on
   Windows.

4. **Initialize Vault** (first time only — creates the 2-of-5 unseal quorum):
   ```bash
   export VAULT_ADDR=https://127.0.0.1:8200
   export VAULT_SKIP_VERIFY=1   # self-signed cert; drop this once using a real one
   ./bootstrap.sh
   ```
   This writes `init-output.json` with 5 unseal key shares and the initial
   root token. **Distribute the 5 shares to 5 different people now, move
   the root token to your offline Admin credential, then delete the file.**

5. **Unseal** (2 of the 5 shares, from 2 different people/machines):
   ```bash
   vault operator unseal   # person 1 enters their share
   vault operator unseal   # person 2 enters their share
   ```

6. **Finish bootstrap** (creates the Transit keys, policies, AppRoles, audit log):
   ```bash
   export VAULT_TOKEN=<the admin/root token>
   ./bootstrap.sh
   ```

## vault-api: key access for services

`vault-api/` is a small Flask service (run by gunicorn) that lets other
services read **public** keys and decrypt through Vault. It never returns
private key material. It sits in `docker-compose.yml` next to Vault.

| Endpoint | Purpose |
| --- | --- |
| `GET /healthz` | liveness (no auth) |
| `GET /v1/transit/<name>/public` | public key of an allowlisted Transit key |
| `POST /v1/transit/<name>/decrypt` | body `{"ciphertext": "vault:vN:..."}`, returns base64 plaintext |
| `GET /v1/mock/<name>/public` | public key of a mock test key (KV v2) |

Security properties:

- Every route except `/healthz` needs `Authorization: Bearer <token>`. The token
  is compared in constant time.
- Key names are checked against a strict regex and against `ALLOWED_TRANSIT_KEYS`.
  Anything else gets a 404 without touching Vault.
- The API logs in to Vault with AppRole `vault-api`. That policy grants read on
  three Transit keys, decrypt on the same keys, and read on `secret/mock-rsa/*`
  only. Private mock keys live under `secret/mock-rsa-private/*`, which the policy
  does not grant.
- The API container runs as UID 10001 and is published on `127.0.0.1:8000` only.

### Setup order

1. `docker compose up -d vault` and unseal it (two people, as above).
2. `./bootstrap.sh` (with `VAULT_TOKEN` set). This also creates the `vault-api`
   AppRole and writes its credentials to `secrets/vault-api/`.
3. Let the container read those files:
   `sudo chown 10001:10001 secrets/vault-api/*`
4. `docker compose up -d --build vault-api`

Until steps 2 and 3 are done, `vault-api` restarts in a loop. That is expected:
it refuses to start without its token, so it never runs unauthenticated.

### Mock RSA keys for tests

```bash
export VAULT_TOKEN=<operator token>
export VAULT_CACERT=$PWD/tls/vault-cert.pem
./scripts/seed-mock-rsa.sh mock-rsa-test
```

This creates an RSA-4096 pair. The public key goes to `secret/mock-rsa/mock-rsa-test`
and the private key to `secret/mock-rsa-private/mock-rsa-test`. The script writes
the private PEM to a temp directory with mode 700 and removes it on exit.
These keys are for testing only.

Run the live test once Vault is unsealed and the API is up:

```bash
cd vault-api && VAULT_INTEGRATION=1 VAULT_ADDR=https://127.0.0.1:8200 \
  VAULT_CACERT=../tls/vault-cert.pem VAULT_API_TOKEN_FILE=../secrets/vault-api/token \
  VAULT_APPROLE_ROLE_ID_FILE=../secrets/vault-api/role-id \
  VAULT_APPROLE_SECRET_ID_FILE=../secrets/vault-api/secret-id \
  ALLOWED_TRANSIT_KEYS=dept-a python -m pytest tests -q
```

Unit tests need no Vault: `cd vault-api && pip install -r requirements.txt pytest && pytest tests -q`.

## Day-to-day

- **Every container restart comes up sealed.** Two people must run
  `vault operator unseal` again before Vault answers anything. This is
  intentional (rule: "one person alone can never unseal the Vault"). If
  that becomes a hassle for a non-lab deployment, see Section 6 of the
  architecture doc on Auto-unseal via a cloud KMS.
- **A department using its key, without ever seeing the private key:**
  ```bash
  vault write transit/sign/dept-b input=$(base64 <<< "payload")
  vault write transit/decrypt/dept-b ciphertext="vault:v1:...."
  ```
- **Revoking a compromised token immediately:**
  ```bash
  vault token revoke <accessor>
  ```
- **Rotating a department's key:**
  ```bash
  vault write -f transit/keys/dept-a/rotate
  ```

## Troubleshooting

- `docker compose ps` shows `unhealthy` right after a restart: expected —
  the healthcheck tolerates the sealed state, but if it still fails, check
  `docker compose logs vault` for a TLS or storage-permission error first.
- Vault logs an mlock/`cap_ipc_lock` warning: harmless for this setup, but
  if the container fails to start over it, add `disable_mlock = true` to
  `config/vault-config.hcl` as a fallback (fine for a lab VM, not for a
  real deployment).
- `vault` CLI can't reach the container: confirm port 8200 is published
  (`docker compose ps`) and that `VAULT_ADDR` points at `https://127.0.0.1:8200`.
- `address already in use` on a fresh Ubuntu box almost always means
  something else is genuinely listening on 8200 — check with
  `sudo ss -tlnp | grep 8200` before assuming it's a container issue.

## What this does **not** include yet

- A real auth method for the Admin human login (OIDC/LDAP) — the admin
  policy is written, but you still need to bind it to whatever Admin
  actually logs in with.
- MFA / device verification / the risk engine — those live in front of
  Vault (an IdP + a small risk-scoring service), not inside the Vault
  container itself. See Sections 7–9 of the architecture doc.
- A production-grade cert (this generates a self-signed one) and
  Auto-unseal (this uses manual Shamir unseal, which needs 2 people
  present on every restart).

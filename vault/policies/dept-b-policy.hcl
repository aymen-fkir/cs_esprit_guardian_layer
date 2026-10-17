# Department B — read-only, scoped to its own Transit key only.
# No create/update/delete on the key itself; sign/verify/decrypt are
# "operate in place" calls — Vault never returns the raw private key.

path "transit/keys/dept-b" {
  capabilities = ["read"]
}

path "transit/sign/dept-b" {
  capabilities = ["update"]
}

path "transit/verify/dept-b" {
  capabilities = ["update"]
}

path "transit/decrypt/dept-b" {
  capabilities = ["update"]
}

path "transit/encrypt/dept-b" {
  capabilities = ["update"]
}

# Explicit deny on the OTHER departments' keys (defense in depth —
# a department policy that grants nothing on these paths already
# denies by default, this just makes the intent visible).
path "transit/keys/dept-a" {
  capabilities = ["deny"]
}

path "transit/keys/dept-c" {
  capabilities = ["deny"]
}

# Never allow policy, auth, or sys administration from this identity.
path "sys/*" {
  capabilities = ["deny"]
}

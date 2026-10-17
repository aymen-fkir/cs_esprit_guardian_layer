# guardian-app: read-only access to the Guardian application secrets.
# No write, no list, no sys/ access.

path "secret/data/guardian/*" {
  capabilities = ["read"]
}

storage "file" {
  path = "/vault/data"
}

listener "tcp" {
  address       = "0.0.0.0:8200"
  tls_disable   = 0
  tls_cert_file = "/vault/tls/vault-cert.pem"
  tls_key_file  = "/vault/tls/vault-key.pem"
}

api_addr     = "https://127.0.0.1:8200"
cluster_addr = "https://127.0.0.1:8201"
ui           = true

# Vault wants to mlock memory so secrets can't be swapped to disk.
# The container is granted IPC_LOCK in docker-compose.yml, so this
# stays disabled; only flip it to "true" if that capability can't be granted.
disable_mlock = false

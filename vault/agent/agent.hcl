# Vault Agent: logs in with AppRole, keeps a token fresh, and renders secrets
# into files that the Guardian application reads. The application never talks
# to Vault and never receives the AppRole credentials.

vault {
  address = "https://vault:8200"
  ca_cert = "/run/vault-tls/vault-cert.pem"
}

auto_auth {
  method "approle" {
    mount_path = "auth/approle"
    config = {
      role_id_file_path                   = "/run/agent-secrets/role-id"
      secret_id_file_path                 = "/run/agent-secrets/secret-id"
      remove_secret_id_file_after_reading = false
    }
  }

  sink "file" {
    config = {
      path = "/run/agent-token/token"
      mode = 0600
    }
  }
}

template {
  source      = "/etc/vault-agent/app.env.ctmpl"
  destination = "/run/app-secrets/app.env"
  perms       = 0600
}

# Agent keeps running after rendering so it can renew the token and refresh
# the file when the secret changes.
exit_after_auth = false

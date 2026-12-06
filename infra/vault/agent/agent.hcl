# Vault Agent sidecar configuration for Flink JobManager & TaskManagers.
# Vault Agent authenticates via AppRole, keeps the client token renewed, polls
# KV v2 secrets on `static_secret_render_interval` to pick up key rotations,
# and atomically renders keys into the shared `vault_keys` Docker volume
# (`/vault/secrets`), which Flink services mount read-only.
#
# Connection settings (VAULT_ADDR, VAULT_NAMESPACE, VAULT_CACERT,
# VAULT_SKIP_VERIFY) are read automatically from environment variables.

pid_file = "/tmp/vault-agent.pid"

vault {
  retry {
    num_retries = 5
  }
}

auto_auth {
  method "approle" {
    config = {
      role_id_file_path                   = "/tmp/vault-auth/role_id"
      secret_id_file_path                 = "/tmp/vault-auth/secret_id"
      remove_secret_id_file_after_reading = false
    }
  }

  sink "file" {
    config = {
      path = "/tmp/vault-auth/token"
      mode = 0600
    }
  }
}

template_config {
  # Re-poll KV v2 secrets regularly so rotated keys propagate automatically.
  static_secret_render_interval = "30s"
  exit_on_retry_failure         = false
  max_connections_per_host      = 10
}

# ---------------------------------------------------------------------------
# Public encryption/verification keys (readable by Flink JobManager/TaskManagers)
# Supports both `rotate_keys.py` schema (`public_key`, `kid`, `fingerprint`)
# and `generate_keys.sh` schema (`key`).
# ---------------------------------------------------------------------------

template {
  destination      = "/vault/secrets/comm/twin/guardian/public.pem"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/twin/guardian/public" -}}
{{- if .Data.data.public_key }}{{ .Data.data.public_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/twin/guardian/public.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/twin/guardian/public" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH

  exec {
    command = [
      "/bin/sh",
      "/vault/config/notify-rotation.sh",
      "comm/twin/guardian/public",
      "/vault/secrets/comm/twin/guardian/public.json",
    ]
    timeout = "5s"
  }
}

template {
  destination      = "/vault/secrets/comm/brain/guardian/public.pem"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/brain/guardian/public" -}}
{{- if .Data.data.public_key }}{{ .Data.data.public_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/brain/guardian/public.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/brain/guardian/public" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH

  exec {
    command = [
      "/bin/sh",
      "/vault/config/notify-rotation.sh",
      "comm/brain/guardian/public",
      "/vault/secrets/comm/brain/guardian/public.json",
    ]
    timeout = "5s"
  }
}

# ---------------------------------------------------------------------------
# Guardian private decryption keys (mode 0640, group 9999 `flink`)
# ---------------------------------------------------------------------------

template {
  destination      = "/vault/secrets/comm/guardian/twin/private.pem"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/twin/private" -}}
{{- if .Data.data.private_key }}{{ .Data.data.private_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/twin/private.json"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/twin/private" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH

  exec {
    command = [
      "/bin/sh",
      "/vault/config/notify-rotation.sh",
      "comm/guardian/twin/private",
      "/vault/secrets/comm/guardian/twin/private.json",
    ]
    timeout = "5s"
  }
}

template {
  destination      = "/vault/secrets/comm/guardian/brain/private.pem"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/brain/private" -}}
{{- if .Data.data.private_key }}{{ .Data.data.private_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/brain/private.json"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/brain/private" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH

  exec {
    command = [
      "/bin/sh",
      "/vault/config/notify-rotation.sh",
      "comm/guardian/brain/private",
      "/vault/secrets/comm/guardian/brain/private.json",
    ]
    timeout = "5s"
  }
}

# ---------------------------------------------------------------------------
# Kafka broker CA certificate & Guardian SASL credentials
# ---------------------------------------------------------------------------

template {
  destination      = "/vault/secrets/broker/kafka/ca.crt"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/broker/kafka/ca" -}}
{{ .Data.data.ca_crt }}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/broker/kafka/guardian.password"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/broker/kafka/guardian" -}}
{{ .Data.data.password }}
{{- end -}}
EOH
}

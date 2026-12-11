# Vault Agent sidecar configuration for Guardian processing services.
# Activated ONLY when ENVIRONMENT=prod (entrypoint.sh stays idle otherwise).
# Vault Agent authenticates via AppRole, keeps the client token renewed, polls
# KV v2 secrets on `static_secret_render_interval` to pick up key rotations,
# renders both current and previous KV v2 versions for restart-safe rotation
# overlap, and atomically writes secrets into the shared `vault_keys` Docker
# volume (`/vault/secrets`), which services mount read-only.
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
# Public encryption keys (current + previous KV v2 version for active_after)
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
  destination      = "/vault/secrets/comm/twin/guardian/public.prev.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/metadata/comm/twin/guardian/public" -}}
{{- $ver := parseInt (printf "%v" .Data.current_version) -}}
{{- if gt $ver 1 -}}
{{- $prev := printf "secret/data/comm/twin/guardian/public?version=%d" ($ver | subtract 1) -}}
{{- with secret $prev -}}
{{ .Data | toJSON }}
{{- end -}}
{{- else -}}{}{{- end -}}
{{- end -}}
EOH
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

template {
  destination      = "/vault/secrets/comm/brain/guardian/public.prev.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/metadata/comm/brain/guardian/public" -}}
{{- $ver := parseInt (printf "%v" .Data.current_version) -}}
{{- if gt $ver 1 -}}
{{- $prev := printf "secret/data/comm/brain/guardian/public?version=%d" ($ver | subtract 1) -}}
{{- with secret $prev -}}
{{ .Data | toJSON }}
{{- end -}}
{{- else -}}{}{{- end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/guardian/public.pem"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/guardian/public" -}}
{{- if .Data.data.public_key }}{{ .Data.data.public_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/guardian/public.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/guardian/public" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH

  exec {
    command = [
      "/bin/sh",
      "/vault/config/notify-rotation.sh",
      "comm/guardian/guardian/public",
      "/vault/secrets/comm/guardian/guardian/public.json",
    ]
    timeout = "5s"
  }
}

template {
  destination      = "/vault/secrets/comm/guardian/guardian/public.prev.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/metadata/comm/guardian/guardian/public" -}}
{{- $ver := parseInt (printf "%v" .Data.current_version) -}}
{{- if gt $ver 1 -}}
{{- $prev := printf "secret/data/comm/guardian/guardian/public?version=%d" ($ver | subtract 1) -}}
{{- with secret $prev -}}
{{ .Data | toJSON }}
{{- end -}}
{{- else -}}{}{{- end -}}
{{- end -}}
EOH
}

# ---------------------------------------------------------------------------
# Guardian private decryption keys (mode 0640, group 9999 `flink`)
# Renders both latest and previous KV v2 versions for restart-safe overlap.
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
  destination      = "/vault/secrets/comm/guardian/twin/private.prev.json"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/metadata/comm/guardian/twin/private" -}}
{{- $ver := parseInt (printf "%v" .Data.current_version) -}}
{{- if gt $ver 1 -}}
{{- $prev := printf "secret/data/comm/guardian/twin/private?version=%d" ($ver | subtract 1) -}}
{{- with secret $prev -}}
{{ .Data | toJSON }}
{{- end -}}
{{- else -}}{}{{- end -}}
{{- end -}}
EOH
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

template {
  destination      = "/vault/secrets/comm/guardian/brain/private.prev.json"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/metadata/comm/guardian/brain/private" -}}
{{- $ver := parseInt (printf "%v" .Data.current_version) -}}
{{- if gt $ver 1 -}}
{{- $prev := printf "secret/data/comm/guardian/brain/private?version=%d" ($ver | subtract 1) -}}
{{- with secret $prev -}}
{{ .Data | toJSON }}
{{- end -}}
{{- else -}}{}{{- end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/guardian/private.pem"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/guardian/private" -}}
{{- if .Data.data.private_key }}{{ .Data.data.private_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/guardian/private.json"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/guardian/private" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH

  exec {
    command = [
      "/bin/sh",
      "/vault/config/notify-rotation.sh",
      "comm/guardian/guardian/private",
      "/vault/secrets/comm/guardian/guardian/private.json",
    ]
    timeout = "5s"
  }
}

template {
  destination      = "/vault/secrets/comm/guardian/guardian/private.prev.json"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/metadata/comm/guardian/guardian/private" -}}
{{- $ver := parseInt (printf "%v" .Data.current_version) -}}
{{- if gt $ver 1 -}}
{{- $prev := printf "secret/data/comm/guardian/guardian/private?version=%d" ($ver | subtract 1) -}}
{{- with secret $prev -}}
{{ .Data | toJSON }}
{{- end -}}
{{- else -}}{}{{- end -}}
{{- end -}}
EOH
}

# ---------------------------------------------------------------------------
# Verdict Ed25519 signing key (used to sign telemetry-confirmation verdicts)
# ---------------------------------------------------------------------------

template {
  destination      = "/vault/secrets/signing/guardian/private.pem"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/signing/guardian/private" -}}
{{- if .Data.data.private_key }}{{ .Data.data.private_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/signing/guardian/private.json"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/signing/guardian/private" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH
}

# ---------------------------------------------------------------------------
# Guardian MCP mutual-TLS client certificate & private key (for action-taker)
# ---------------------------------------------------------------------------

template {
  destination      = "/vault/secrets/mcp/guardian/guardian.cert.pem"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/mcp/guardian" -}}
{{- if .Data.data.cert_pem }}{{ .Data.data.cert_pem }}{{ else if .Data.data.certificate }}{{ .Data.data.certificate }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/mcp/guardian/guardian.key.pem"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/mcp/guardian" -}}
{{- if .Data.data.key_pem }}{{ .Data.data.key_pem }}{{ else if .Data.data.private_key }}{{ .Data.data.private_key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/mcp/ca.crt"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/mcp/ca" -}}
{{- if .Data.data.ca_cert }}{{ .Data.data.ca_cert }}{{ else if .Data.data.ca_crt }}{{ .Data.data.ca_crt }}{{ end -}}
{{- end -}}
EOH
}

# ---------------------------------------------------------------------------
# Kafka broker CA certificate & Guardian-stack SASL credentials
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

template {
  destination      = "/vault/secrets/broker/kafka/action_taker.password"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/broker/kafka/action_taker" -}}
{{ .Data.data.password }}
{{- end -}}
EOH
}

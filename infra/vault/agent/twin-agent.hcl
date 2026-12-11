# Vault Agent sidecar configuration for Mock Twin (`twin-app` AppRole).
# Activated ONLY when ENVIRONMENT=prod (twin-entrypoint.sh stays idle otherwise).
# Renders Guardian's Twin-channel public key (current + previous version for
# active_after overlap) plus Kafka CA and Twin SASL credentials into `/vault/secrets`.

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
  static_secret_render_interval = "30s"
  exit_on_retry_failure         = false
  max_connections_per_host      = 10
}

# ---------------------------------------------------------------------------
# Twin -> Guardian public X25519 encryption key (current + previous version)
# ---------------------------------------------------------------------------

template {
  destination      = "/vault/secrets/comm/guardian/twin/public.pem"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/twin/public" -}}
{{- if .Data.data.public_key }}{{ .Data.data.public_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/twin/public.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/comm/guardian/twin/public" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/comm/guardian/twin/public.prev.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/metadata/comm/guardian/twin/public" -}}
{{- $ver := parseInt (printf "%v" .Data.current_version) -}}
{{- if gt $ver 1 -}}
{{- $prev := printf "secret/data/comm/guardian/twin/public?version=%d" ($ver | subtract 1) -}}
{{- with secret $prev -}}
{{ .Data | toJSON }}
{{- end -}}
{{- else -}}{}{{- end -}}
{{- end -}}
EOH
}

# ---------------------------------------------------------------------------
# Guardian verdict Ed25519 verification public key (telemetry-confirmation)
# ---------------------------------------------------------------------------

template {
  destination      = "/vault/secrets/signing/guardian/public.pem"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/signing/guardian/public" -}}
{{- if .Data.data.public_key }}{{ .Data.data.public_key }}{{ else if .Data.data.key }}{{ .Data.data.key }}{{ end -}}
{{- end -}}
EOH
}

template {
  destination      = "/vault/secrets/signing/guardian/public.json"
  perms            = "0644"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/signing/guardian/public" -}}
{{ .Data | toJSON }}
{{- end -}}
EOH
}

# ---------------------------------------------------------------------------
# Kafka broker CA certificate & Twin SASL password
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
  destination      = "/vault/secrets/broker/kafka/twin.password"
  perms            = "0640"
  create_dest_dirs = true
  contents         = <<EOH
{{- with secret "secret/data/broker/kafka/twin" -}}
{{ .Data.data.password }}
{{- end -}}
EOH
}

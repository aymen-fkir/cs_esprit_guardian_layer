# Directional communication keys (X25519 JWE)
path "secret/data/comm/guardian/twin/private"          { capabilities = ["read"] }
path "secret/data/comm/guardian/brain/private"         { capabilities = ["read"] }
path "secret/data/comm/guardian/guardian/private"      { capabilities = ["read"] }
path "secret/data/comm/guardian/guardian/public"       { capabilities = ["read"] }
path "secret/data/comm/twin/guardian/public"           { capabilities = ["read"] }
path "secret/data/comm/brain/guardian/public"          { capabilities = ["read"] }
path "secret/metadata/comm/guardian/twin/private"      { capabilities = ["read"] }
path "secret/metadata/comm/guardian/brain/private"     { capabilities = ["read"] }
path "secret/metadata/comm/guardian/guardian/private"  { capabilities = ["read"] }
path "secret/metadata/comm/guardian/guardian/public"   { capabilities = ["read"] }
path "secret/metadata/comm/twin/guardian/public"       { capabilities = ["read"] }
path "secret/metadata/comm/brain/guardian/public"      { capabilities = ["read"] }

# Verdict Ed25519 signing keypair (telemetry-confirmation signatures)
path "secret/data/signing/guardian/private"     { capabilities = ["read"] }
path "secret/data/signing/guardian/public"      { capabilities = ["read"] }
path "secret/metadata/signing/guardian/private" { capabilities = ["read"] }
path "secret/metadata/signing/guardian/public"  { capabilities = ["read"] }

# Guardian MCP mutual-TLS client certificate, private key & CA
path "secret/data/mcp/guardian"     { capabilities = ["read"] }
path "secret/metadata/mcp/guardian" { capabilities = ["read"] }
path "secret/data/mcp/ca"           { capabilities = ["read"] }
path "secret/metadata/mcp/ca"       { capabilities = ["read"] }

# Kafka broker auth (Guardian-stack credentials + shared public CA certificate)
path "secret/data/broker/kafka/guardian"         { capabilities = ["read"] }
path "secret/metadata/broker/kafka/guardian"     { capabilities = ["read"] }
path "secret/data/broker/kafka/action_taker"     { capabilities = ["read"] }
path "secret/metadata/broker/kafka/action_taker" { capabilities = ["read"] }
path "secret/data/broker/kafka/ca"               { capabilities = ["read"] }
path "secret/metadata/broker/kafka/ca"           { capabilities = ["read"] }

# Supabase PostgreSQL service role credentials (Guardian-only)
path "secret/data/supabase_db_roles/*"     { capabilities = ["read"] }
path "secret/metadata/supabase_db_roles/*" { capabilities = ["read", "list"] }

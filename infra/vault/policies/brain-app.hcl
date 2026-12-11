# Directional communication keys (X25519 JWE)
path "secret/data/comm/brain/guardian/private"     { capabilities = ["read"] }
path "secret/data/comm/brain/twin/private"         { capabilities = ["read"] }
path "secret/data/comm/guardian/brain/public"      { capabilities = ["read"] }
path "secret/data/comm/twin/brain/public"          { capabilities = ["read"] }
path "secret/metadata/comm/brain/guardian/private" { capabilities = ["read"] }
path "secret/metadata/comm/brain/twin/private"     { capabilities = ["read"] }
path "secret/metadata/comm/guardian/brain/public"  { capabilities = ["read"] }
path "secret/metadata/comm/twin/brain/public"      { capabilities = ["read"] }

# Verdict Ed25519 verification public key (telemetry-confirmation signatures)
path "secret/data/signing/guardian/public"     { capabilities = ["read"] }
path "secret/metadata/signing/guardian/public" { capabilities = ["read"] }

# Kafka broker auth (own credentials + shared public CA certificate)
path "secret/data/broker/kafka/brain"     { capabilities = ["read"] }
path "secret/metadata/broker/kafka/brain" { capabilities = ["read"] }
path "secret/data/broker/kafka/ca"        { capabilities = ["read"] }
path "secret/metadata/broker/kafka/ca"    { capabilities = ["read"] }

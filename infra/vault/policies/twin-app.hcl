# Directional communication keys (X25519 JWE)
path "secret/data/comm/twin/guardian/private"     { capabilities = ["read"] }
path "secret/data/comm/twin/brain/private"        { capabilities = ["read"] }
path "secret/data/comm/guardian/twin/public"      { capabilities = ["read"] }
path "secret/data/comm/brain/twin/public"         { capabilities = ["read"] }
path "secret/metadata/comm/twin/guardian/private" { capabilities = ["read"] }
path "secret/metadata/comm/twin/brain/private"    { capabilities = ["read"] }
path "secret/metadata/comm/guardian/twin/public"  { capabilities = ["read"] }
path "secret/metadata/comm/brain/twin/public"     { capabilities = ["read"] }

# Verdict Ed25519 verification public key (telemetry-confirmation signatures)
path "secret/data/signing/guardian/public"     { capabilities = ["read"] }
path "secret/metadata/signing/guardian/public" { capabilities = ["read"] }

# Kafka broker auth (own credentials + shared public CA certificate)
path "secret/data/broker/kafka/twin"     { capabilities = ["read"] }
path "secret/metadata/broker/kafka/twin" { capabilities = ["read"] }
path "secret/data/broker/kafka/ca"       { capabilities = ["read"] }
path "secret/metadata/broker/kafka/ca"   { capabilities = ["read"] }

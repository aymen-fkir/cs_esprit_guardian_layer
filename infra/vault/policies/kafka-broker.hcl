# Full read access to all Kafka broker secrets (SASL users, CA, TLS keystores)
path "secret/data/broker/kafka/*"     { capabilities = ["read"] }
path "secret/metadata/broker/kafka/*" { capabilities = ["read", "list"] }

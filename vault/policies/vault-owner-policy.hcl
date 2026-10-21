# vault-owner : la seule identité autorisée à utiliser Vault.
path "transit/keys/guardian" {
  capabilities = ["create", "read", "update"]
}
path "transit/sign/guardian"    { capabilities = ["update"] }
path "transit/verify/guardian"  { capabilities = ["update"] }
path "transit/encrypt/guardian" { capabilities = ["update"] }
path "transit/decrypt/guardian" { capabilities = ["update"] }

path "secret/data/guardian/*" {
  capabilities = ["create", "read", "update"]
}
# Rien d'autre : pas de sys/*, pas d'administration de policies ou d'auth.

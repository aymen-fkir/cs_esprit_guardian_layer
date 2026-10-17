# vault-api — the only identity the API container uses.
#
# Read-only on the public side of the department Transit keys, decrypt on the
# same keys, and read on the mock test-key PUBLIC path only. There is no path
# for private material, no write, and no sys/ access.

path "transit/keys/dept-a" {
  capabilities = ["read"]
}
path "transit/keys/dept-b" {
  capabilities = ["read"]
}
path "transit/keys/dept-c" {
  capabilities = ["read"]
}

path "transit/decrypt/dept-a" {
  capabilities = ["update"]
}
path "transit/decrypt/dept-b" {
  capabilities = ["update"]
}
path "transit/decrypt/dept-c" {
  capabilities = ["update"]
}

# Mock test keys: the API reads the public_key_pem field only.
# The private key is stored under secret/mock-rsa-private/ and is NOT granted here.
path "secret/data/mock-rsa/*" {
  capabilities = ["read"]
}

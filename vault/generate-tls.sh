#!/usr/bin/env bash
# CA interne + certificat serveur partagé par vault-1/2/3 (SAN pour chaque nom).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p tls && cd tls
rm -f ./*.pem ./*.csr ./*.srl ./*.cnf

openssl genrsa -out ca-key.pem 4096 2>/dev/null
openssl req -x509 -new -nodes -key ca-key.pem -sha256 -days 365 \
  -subj "/CN=guardian-vault-ca" -out ca.pem

cat > san.cnf <<SAN
[req]
distinguished_name = dn
prompt = no
[dn]
CN = vault
[v3]
subjectAltName = DNS:vault-1,DNS:vault-2,DNS:vault-3,DNS:localhost,IP:127.0.0.1
extendedKeyUsage = serverAuth,clientAuth
SAN

openssl genrsa -out vault-key.pem 2048 2>/dev/null
openssl req -new -key vault-key.pem -out vault.csr -config san.cnf
openssl x509 -req -in vault.csr -CA ca.pem -CAkey ca-key.pem -CAcreateserial \
  -out vault.pem -days 365 -sha256 -extensions v3 -extfile san.cnf 2>/dev/null

chmod 644 vault-key.pem
rm -f vault.csr san.cnf ca.srl
echo "TLS généré dans $(pwd) : ca.pem, vault.pem, vault-key.pem"

#!/usr/bin/env bash
# Generates a self-signed cert/key pair for Vault's TLS listener.
# Good enough for a lab/class VM; swap for a real CA-issued cert before
# this ever faces a real network.
set -euo pipefail

CERT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/tls"
mkdir -p "$CERT_DIR"

if [[ -f "$CERT_DIR/vault-cert.pem" && -f "$CERT_DIR/vault-key.pem" ]]; then
  echo "TLS cert already exists in $CERT_DIR — remove it first if you want to regenerate."
  exit 0
fi

openssl req -x509 -newkey rsa:4096 -days 365 -nodes \
  -keyout "$CERT_DIR/vault-key.pem" \
  -out "$CERT_DIR/vault-cert.pem" \
  -subj "/CN=vault" \
  -addext "subjectAltName=DNS:vault,DNS:localhost,IP:127.0.0.1"

# 644, not 600: Vault runs as a non-root user inside the container, and
# the file is owned by whatever user generated it (often root, e.g. when
# generated via a throwaway container). 600 would leave Vault unable to
# read its own listener key. Fine for a self-signed lab cert; use a
# tighter, UID-matched setup before this ever holds a real key.
chmod 644 "$CERT_DIR/vault-key.pem"
chmod 644 "$CERT_DIR/vault-cert.pem"

echo "Generated $CERT_DIR/vault-cert.pem and $CERT_DIR/vault-key.pem (self-signed, 365 days)."

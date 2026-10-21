# HashiCorp Vault : architecture, exploitation et intégration Python (`hvac`)

> Issue #90 — documentation uniquement. Aucun secret réel dans ce fichier : toutes les valeurs sont des exemples (`XXXX`).

## 1. Architecture et exploitation

### 1.1 Topologie du cluster

Le cluster Vault est composé de plusieurs nœuds (1 actif + N standby) :

- **Stockage intégré Raft** : les données sont répliquées entre nœuds. Raft élit un *leader* ; seules les écritures passent par lui, un quorum (`n/2 + 1`) est requis. Avec 3 nœuds, on tolère 1 panne ; avec 5, on en tolère 2.
- **Nœud actif / standby** : un seul nœud est actif. Les standby redirigent ou transfèrent les requêtes vers l'actif et prennent le relais en cas de panne.
- **Serf (gossip)** : utilisé par le système de membership/détection de pannes pour que les nœuds se découvrent et suivent leur état. Il ne transporte pas de secrets.
- **Ports** : `8200` (API), `8201` (communication inter-nœuds du cluster).

Configuration type d'un nœud (`vault.hcl`) :

```hcl
storage "raft" {
  path    = "/vault/data"
  node_id = "vault-1"

  retry_join { leader_api_addr = "https://vault-2:8200" }
  retry_join { leader_api_addr = "https://vault-3:8200" }
}

listener "tcp" {
  address         = "0.0.0.0:8200"
  cluster_address = "0.0.0.0:8201"
  tls_cert_file   = "/vault/tls/vault.crt"
  tls_key_file    = "/vault/tls/vault.key"
  tls_client_ca_file = "/vault/tls/ca.crt"
}

api_addr     = "https://vault-1:8200"
cluster_addr = "https://vault-1:8201"
ui           = false
```

Vérifier l'état :

```bash
vault operator raft list-peers
vault status
```

### 1.2 Modèle de sécurité

- **TLS** : l'API et le trafic cluster sont chiffrés. Les clients doivent faire confiance à la CA qui a signé le certificat Vault (`VAULT_CACERT`). Ne jamais désactiver la vérification (`verify=False`).
- **Chiffrement au repos** : tout ce qui est écrit dans le stockage Raft est chiffré par une *encryption key* interne, elle-même protégée par la *root key*.
- **Seal / unseal** : au démarrage Vault est *sealed*. La root key est découpée en parts (Shamir, ex. 5 parts, seuil 3). Il faut le seuil de parts pour déverrouiller :

```bash
  vault operator unseal   # répété avec 3 parts différentes
```

  Les unseal keys et le root token ne doivent jamais figurer dans le dépôt, un `.env`, la CI ou un `docker-compose.yml`. Les distribuer à des personnes différentes ; le root token est révoqué après l'initialisation, et on utilise des tokens à portée limitée.
- **Moteurs de secrets utilisés** :
  - **KV v2** (`secret/`) : secrets applicatifs versionnés (identifiants, paramètres).
  - **Transit** : clés cryptographiques (ex. RSA-4096 par département). Les clés **ne sortent jamais de Vault** ; les services envoient le chiffré et reçoivent le clair (voir §3).
- **Audit** : activer un audit device pour tracer chaque accès.

### 1.3 Contrôle d'accès et workflow AppRole

1. L'opérateur définit une **policy** au moindre privilège :

```hcl
   # policy guardian-app
   path "secret/data/guardian/*"     { capabilities = ["read"] }
   path "transit/decrypt/dept-*"     { capabilities = ["update"] }
```

2. Il crée un **rôle AppRole** associé :

```bash
   vault auth enable approle
   vault write auth/approle/role/guardian-app \
       token_policies="guardian-app" \
       token_ttl=15m token_max_ttl=1h \
       secret_id_ttl=24h secret_id_num_uses=0
```

3. Le **Role ID** (identifiant, peu sensible) est fourni avec le déploiement ; le **Secret ID** (sensible) est injecté à l'exécution (secret Docker/orchestrateur), jamais commité.
4. Le service échange `role_id + secret_id` contre un **token client** à durée limitée, utilisé pour toutes les requêtes.

## 2. Intégration Python (`hvac`)

```bash
pip install hvac
```

### 2.1 Initialisation du client (HTTPS)

```python
import os
import hvac

def make_client() -> hvac.Client:
    return hvac.Client(
        url=os.environ["VAULT_ADDR"],          # ex. https://vault-1:8200
        verify=os.environ.get("VAULT_CACERT", True),  # chemin vers la CA, jamais False
        timeout=10,
    )
```

### 2.2 Authentification AppRole

```python
def login(client: hvac.Client) -> None:
    resp = client.auth.approle.login(
        role_id=os.environ["VAULT_ROLE_ID"],
        secret_id=os.environ["VAULT_SECRET_ID"],
    )
    # le client stocke automatiquement le token
    assert client.is_authenticated()
    return resp["auth"]["lease_duration"]  # durée de vie du token (s)
```

### 2.3 Lire un secret (KV v2)

```python
def read_secret(client: hvac.Client, path: str) -> dict:
    r = client.secrets.kv.v2.read_secret_version(
        path=path,                 # ex. "guardian/db"
        mount_point="secret",
        raise_on_deleted_version=True,
    )
    return r["data"]["data"]       # le payload est sous data.data en KV v2
```

### 2.4 Écrire / mettre à jour un secret (si la policy l'autorise)

```python
def write_secret(client: hvac.Client, path: str, data: dict) -> None:
    client.secrets.kv.v2.create_or_update_secret(
        path=path, secret=data, mount_point="secret"
    )
```

Pour une mise à jour partielle sans écraser : `client.secrets.kv.v2.patch(path=..., secret={...})`.
Il faut la capability `create`/`update` sur `secret/data/<path>` ; sinon `hvac.exceptions.Forbidden`.

### 2.5 Gestion du token et nettoyage

```python
import time, threading
from hvac.exceptions import Forbidden, InvalidRequest

class VaultSession:
    def __init__(self):
        self.client = make_client()
        self._ttl = login(self.client)
        self._stop = threading.Event()
        threading.Thread(target=self._renew_loop, daemon=True).start()

    def _renew_loop(self):
        while not self._stop.wait(self._ttl * 0.66):   # renouveler aux 2/3 du TTL
            try:
                r = self.client.auth.token.renew_self()
                self._ttl = r["auth"]["lease_duration"]
            except (Forbidden, InvalidRequest):
                # token expiré ou au max_ttl : se réauthentifier
                self._ttl = login(self.client)

    def close(self):
        self._stop.set()
        try:
            self.client.auth.token.revoke_self()       # révoque le token
        finally:
            self.client.adapter.close()                # ferme la session HTTP
```

Bonnes pratiques :

- Token à TTL court, renouvelé ; réauthentification AppRole quand `max_ttl` est atteint.
- Mettre les secrets en cache en mémoire le temps nécessaire, ne pas les écrire dans les logs.
- Appeler `close()` à l'arrêt du service (`atexit`, signal handler).
- Ne jamais mettre `VAULT_SECRET_ID` dans le code, l'image Docker ou la CI.
- Gérer `hvac.exceptions.VaultDown` / `Forbidden` avec des retries bornés.

## 3. Déchiffrement via Transit (clé du département)

Les clés RSA-4096 par département sont dans le moteur Transit : l'application n'a jamais la clé privée.

```python
import base64

def decrypt_for_department(client: hvac.Client, dept: str, ciphertext_b64: str) -> bytes:
    r = client.secrets.transit.decrypt_data(
        name=f"dept-{dept}",               # nom de la clé Transit
        ciphertext=ciphertext_b64,
        mount_point="transit",
    )
    return base64.b64decode(r["data"]["plaintext"])
```

Points à vérifier :

- Le format du `ciphertext` doit être celui attendu par Transit (`vault:v1:...`). Un payload chiffré hors Vault avec la clé publique RSA doit être encapsulé au format Transit, ou la clé importée selon le mode choisi ; à valider avec l'équipe DevOps.
- La policy n'autorise `update` que sur `transit/decrypt/dept-*` nécessaire au service, pas `export`.

## 4. Checklist de sécurité

- [ ] TLS actif, `verify` pointe vers la CA, jamais `False`
- [ ] Root token révoqué, unseal keys hors dépôt
- [ ] Policies au moindre privilège, TTL courts
- [ ] Secret ID injecté à l'exécution, absent de la CI et de `docker-compose.yml`
- [ ] Audit device activé
- [ ] Sauvegarde de snapshots Raft : `vault operator raft snapshot save`

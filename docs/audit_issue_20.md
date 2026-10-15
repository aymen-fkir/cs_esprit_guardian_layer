# Audit #20 : déchiffrement des payloads et vulnérabilités

**Périmètre :** `src/guardian_layer/utils/helpers.py` (`load_private_key`, `decrypt_data`, RSA-OAEP SHA-256)
**Méthode :** lecture du code + 16 tests adverses (`tests/utils/test_helpers_security.py`)
**Résultat global :** 218 tests réussis, 1 échec attendu (xfail), 0 échec, après correction.

## 1. Constats

| # | Constat | Sévérité | Statut |
|---|---------|----------|--------|
| F1 | Payload modifié, tronqué, vide, aléatoire ou de 5 Mo : rejeté | - | Conforme |
| F2 | Mauvaise clé : rejetée, messages d'erreur identiques (pas d'oracle de padding) | - | Conforme |
| F3 | Payload chiffré en SHA-1 : rejeté (seul SHA-256 accepté) | - | Conforme |
| F4 | Fichier absent ou PEM invalide : erreur levée | - | Conforme |
| F5 | Clé RSA 1024 bits acceptée sans contrôle de taille | Haute | **Corrigé** : `MIN_RSA_KEY_SIZE = 2048`, la fonction renvoie `None` en dessous |
| F6 | `load_private_key` renvoie `None` pour une clé invalide au lieu de lever une erreur | Moyenne | Ouvert (comportement imposé par un test existant) |
| F7 | Rejeu : le déchiffrement RSA est sans état, un même payload est accepté indéfiniment | Haute | Ouvert (à traiter dans le consumer) |

## 2. Détail

**F5 (corrigé).** Le test `test_weak_key_size_rejected` échouait : une clé RSA-1024 était chargée normalement. Correction dans `helpers.py` : constante `MIN_RSA_KEY_SIZE = 2048` et rejet des clés plus petites.

**F6 (ouvert).** `decrypt_data(data, None)` échoue plus loin avec une erreur peu explicite si l'appelant ne vérifie pas le `None`. Recommandation : lever une exception explicite (par exemple `ValueError`) et adapter le test `test_load_private_key_rejects_non_rsa_key`.

**F7 (ouvert).** Recommandation : inclure dans chaque payload un `nonce` unique et un `timestamp`, rejeter les doublons et les messages hors fenêtre (ex. 300 s), stocker les nonces vus avec une durée de vie (TTL).

## 3. Autres recommandations

- Limiter la taille du corps de requête avant tout traitement (déni de service).
- Si les clés sont gérées par Vault (Transit, RSA-4096 non exportable), éviter de charger une clé privée PEM locale en production.
- RSA-OAEP ne chiffre que de petits messages : prévoir un chiffrement hybride (AES-GCM + RSA-OAEP) pour les gros payloads.
- Le projet exige Python 3.11 ou plus (`StrEnum`, dates ISO avec `Z`) : à documenter dans le README.

## 4. Limites

Le consumer et l'orchestrateur n'ont pas été audités. Les commentaires de l'issue #20 n'ont pas été intégrés.

## 5. Audit de l'API et de l'infrastructure (complément)

**État du dépôt.** `orchestrator.py` est vide (0 ligne) et il n'existe aucun module consumer. Aucune route HTTP (FastAPI, Flask) n'est présente, ni sur la branche, ni sur `main`. Il n'y a donc pas d'API exposée à auditer aujourd'hui ; les points ci-dessous sont des exigences pour l'implémentation.

**Recherche de motifs dangereux (`src/` et `main`).** Aucun usage de `pickle`, `eval`, `exec`, `subprocess`, `os.system`, `yaml.load`, `verify=False`, ni de secret écrit en dur. Le modèle XGBoost est chargé depuis `model.json` (format sans pickle).

| # | Constat | Sévérité | Statut |
|---|---------|----------|--------|
| A1 | Couche Postgres : requêtes paramétrées, table choisie dans une liste fixe via `sql.Identifier`, validation Pydantic | - | Conforme |
| A2 | Elasticsearch : mot de passe lu dans `ELASTICSEARCH_PASSWORD`, refus de démarrer s'il manque | - | Conforme |
| A3 | Elasticsearch : aucun contrôle que l'endpoint est en `https://` ; l'authentification basique transiterait en clair avec `http://` | Moyenne | Ouvert : refuser un endpoint non HTTPS |
| A4 | Clé privée RSA lue depuis un fichier PEM non chiffré (`password=None`) | Moyenne | Ouvert : privilégier Vault Transit (clés non exportables) |
| A5 | Messages `LookupError` contenant identifiant et nom de table | Faible | Ouvert : ne pas renvoyer ces détails à un client |
| A6 | Consumer et orchestrateur absents : authentification, limitation de débit, taille maximale des requêtes et anti-rejeu à prévoir | Haute | À implémenter |

**Exigences pour le consumer et l'orchestrateur.** Authentifier chaque appel, valider le schéma du payload après déchiffrement, limiter le débit et la taille des messages, vérifier un nonce et un horodatage (anti-rejeu), ne jamais journaliser de clé, de mot de passe ni de payload en clair.

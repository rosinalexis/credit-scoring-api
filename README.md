# API de scoring crédit

« Prêt à dépenser » veut noter ses demandes de crédit en quasi temps réel.
Ce dépôt met en production, derrière une API, le modèle LightGBM construit au projet 6 : il prédit la
probabilité de défaut d'un client, puis accorde ou refuse le crédit.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), qui installe aussi Python 3.12.

```bash
uv sync
```

## Lancer l'API

L'API a besoin d'une clé d'au moins 32 caractères. Copier `.env.example` en `.env`, puis y coller une
clé générée avec :

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Avec Docker :

```bash
docker compose pull                # dernière image déployée par la CI/CD
docker compose up -d               # ajouter --build pour construire l'image depuis ce dépôt
```

Sans Docker : `uv run uvicorn src.main:app`

L'API écoute sur http://127.0.0.1:8000. La documentation Swagger est sur http://127.0.0.1:8000/docs :
le bouton **Authorize** demande la clé, et `/predict` est prérempli avec un client inventé.

## Calculer un score

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "X-API-Key: <clé>" -H "Content-Type: application/json" \
  -d @exemples/client_fictif.json
```

```json
{"proba_defaut": 0.450286980289931, "decision": "accordé"}
```

La décision est `refusé` si la probabilité est supérieure ou égale au seuil métier de 0,49.

| Code | Signification |
|---|---|
| 200 | Score calculé |
| 401 | Clé d'API absente ou invalide |
| 422 | Dossier incomplet, valeur hors plage ou mauvais type ; la réponse indique le champ |

**Le dossier doit être complet** : 11 champs clés contrôlés un par un, et les 354 autres features du
modèle dans `autres_features`. Une valeur inconnue s'écrit `null`. L'API calcule elle-même les 6
dernières features (ratios et indicateur d'emploi inconnu).

Pourquoi cette exigence : avec 17 features sur 371, le modèle répond encore, mais 24 % des décisions
changent (mesuré sur les 61 502 clients de test du projet 6).

Le même calcul sans API : `uv run python -m src.inference exemples/client_fictif.json`

MLflow affiche un avertissement sur les versions de pandas et numpy : le modèle a été enregistré
avec pandas 3, ce dépôt utilise pandas 2. Les scores ont été comparés sur 20 000 clients : ils sont
identiques.

## Tests

```bash
uv run pytest
```

## CI/CD

`.github/workflows/ci-cd.yml` enchaîne trois jobs. Chacun ne démarre que si le précédent a réussi.

| Job | Rôle | Pull request | Push sur `main` |
|---|---|---|---|
| `test` | `ruff` et `pytest` | oui | oui |
| `build` | Construit l'image, la lance et lui demande un score | oui | oui, puis publie l'image sur GHCR |
| `deploy` | Télécharge l'image publiée, la relance, puis la désigne comme `latest` | non | oui |

L'environnement cible est simulé : la mise à jour d'une machine se fait avec `docker compose pull`
puis `docker compose up -d`.

## Structure

| Dossier | Contenu |
|---|---|
| `src/` | API (`main.py`), format des données (`schemas.py`), inférence et configuration |
| `model/` | Modèle MLflow `credit_scoring@production`, version 1 : LightGBM et seuil métier |
| `tests/` | Tests de l'API et du calcul des features |
| `scripts/` | Vérification d'une image Docker, utilisée par la CI/CD |
| `exemples/` | Client inventé, utilisé par Swagger, les tests et la CI/CD |
| `entrainement/` | Notebooks et code du projet 6 qui ont produit le modèle |

## Données

Les données Home Credit (Kaggle) ne sont pas publiées : ni les fichiers d'origine, ni les exemples
de clients que MLflow joint au modèle.

## Git

`main` contient la version stable. Chaque sujet est développé dans une branche courte
(`feat/...`, `fix/...`, `docs/...`), puis fusionné dans `main` par pull request.

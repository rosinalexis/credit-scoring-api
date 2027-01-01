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

Copier `.env.example` en `.env`, puis y remplacer les valeurs `change-moi` : la clé d'API, et le mot de
passe de la base (deux fois le même). Pour générer une valeur :

```bash
uv run python -c "import secrets; print(secrets.token_hex(32))"
```

Avec Docker :

```bash
docker compose pull                # dernière image déployée par la CI/CD
docker compose up -d               # ajouter --build pour construire l'image depuis ce dépôt
```

Cette commande lance l'API et la base PostgreSQL qui enregistre les appels.

Pour développer, l'API peut tourner hors de Docker : `docker compose up -d db`, puis
`uv run uvicorn src.main:app`.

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

## Suivre l'API en production

Chaque appel à `/predict`, réussi ou non, est enregistré dans la table `appels` de PostgreSQL : date,
code HTTP, temps total, temps d'inférence, dossier, score, décision, cause d'erreur. Il est aussi écrit
dans les logs en JSON, sans le dossier. Si la base est en panne, l'API continue de répondre et le
signale dans ses logs.

![Table des appels](reports/figures/04_stockage_appels.png)

### Simuler du trafic

Il faut le fichier `dataset.parquet` du projet 6, qui n'est pas publié. L'API doit être lancée.

```bash
uv sync --group monitoring
uv run python -m scripts.preparer_donnees <chemin de dataset.parquet>
uv run python -m scripts.simuler_trafic normale
uv run python -m scripts.simuler_trafic drift
```

### Analyser

```bash
uv run streamlit run src/dashboard.py     # dashboard sur http://127.0.0.1:8501
uv run python -m scripts.analyser         # même analyse dans le terminal, code 1 si alerte
uv run python -m scripts.purger_appels    # supprime les appels de plus de 90 jours
```

`analyser` enregistre aussi le rapport Evidently détaillé dans `reports/drift.html`.

### Interpréter

Les appels sont analysés par fenêtres de 2 000.

| Mesure | Alerte | Que faire |
|---|---|---|
| Taux d'erreur | 5 % ou plus | Lire « Causes des erreurs » : l'appelant envoie-t-il un mauvais format ? |
| Latence p95 | 20 ms ou plus (10 fois le temps mesuré) | 5 % des appels sont lents : regarder la charge de la machine |
| Distance d'un champ | 0,1 ou plus | Les clients ont changé : chercher la cause (saisie, unité, économie) avant de réentraîner |
| Écart de valeurs manquantes | 10 points ou plus | Une source de données est peut-être en panne |
| Distance de `proba_defaut` | 0,1 ou plus | Les décisions changent : comparer le taux de refus à celui d'avant |

Un drift ne prouve pas que le modèle se trompe. Choix des seuils, résultats et limites :
[étude du drift](docs/etude_drift.md).

## Performances

L'API répond en 1,5 ms (p50) et 2,2 ms (p99), mesuré sur 1 983 appels envoyés un par un dans Docker. Elle
n'exécute pas l'enveloppe MLflow mais un export au format natif de LightGBM, qui donne exactement les
mêmes scores 10 fois plus vite. Goulots, essais et mesures : [rapport d'optimisation](docs/rapport_optimisation.md).

Après un changement de modèle dans `model/`, refaire l'export :

```bash
uv sync --group optimisation
uv run python -m scripts.exporter_modele
```

## Tests

```bash
uv sync --all-groups
uv run pytest
```

## CI/CD

`.github/workflows/ci-cd.yml` enchaîne trois jobs. Chacun ne démarre que si le précédent a réussi.

| Job | Rôle | Pull request | Push sur `main` |
|---|---|---|---|
| `test` | `ruff` et `pytest` | oui | oui |
| `build` | Construit l'image, la lance avec sa base, lui demande un score et vérifie qu'il est enregistré | oui | oui, puis publie l'image sur GHCR |
| `deploy` | Télécharge l'image publiée, la relance, puis la désigne comme `latest` | non | oui |

L'environnement cible est simulé : la mise à jour d'une machine se fait avec `docker compose pull`
puis `docker compose up -d`.

## Structure

| Dossier | Contenu |
|---|---|
| `src/` | API (`main.py`), format des données (`schemas.py`), inférence, stockage des appels, analyse (`monitoring.py`) et dashboard |
| `model/` | Modèle d'origine : MLflow `credit_scoring@production`, version 1 |
| `model_optimise/` | Modèle servi par l'API : le même, au format natif de LightGBM |
| `tests/` | Tests de l'API, du suivi et de l'analyse |
| `scripts/` | Trafic simulé, analyse automatique, purge, export et comparaison des modèles, vérification d'une image Docker |
| `docs/` | Étude du drift, rapport d'optimisation |
| `reports/figures/` | Captures du dashboard et de la base, graphique de latence |
| `exemples/` | Client inventé, utilisé par Swagger, les tests et la CI/CD |
| `entrainement/` | Notebooks et code du projet 6 qui ont produit le modèle |

## Données

Les données Home Credit (Kaggle) ne sont pas publiées : ni les fichiers d'origine, ni les exemples
de clients que MLflow joint au modèle.

## Git

`main` contient la version stable. Chaque sujet est développé dans une branche courte
(`feat/...`, `fix/...`, `docs/...`), puis fusionné dans `main` par pull request.

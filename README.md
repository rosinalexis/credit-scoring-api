# API de scoring crédit

« Prêt à dépenser » veut noter ses demandes de crédit en quasi temps réel.
Ce dépôt prépare la mise en production du modèle LightGBM construit au projet 6 : il prédit la
probabilité de défaut d'un client, puis accorde ou refuse le crédit.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), qui installe aussi Python 3.12.

```bash
uv sync
```

## Calculer un score

```bash
uv run python -m src.inference exemples/client_fictif.json
```

Le script affiche `proba_defaut` et `decision` : `refusé` si la probabilité est supérieure ou égale
au seuil métier de 0,49, sinon `accordé`. Le client d'exemple est inventé. Les features absentes du
fichier sont traitées comme des valeurs manquantes.

MLflow affiche un avertissement sur les versions de pandas et numpy : le modèle a été enregistré
avec pandas 3, ce dépôt utilise pandas 2. Les scores ont été comparés sur 20 000 clients : ils sont
identiques.

## Structure

| Dossier | Contenu |
|---|---|
| `src/` | Configuration et script d'inférence |
| `model/` | Modèle MLflow `credit_scoring@production`, version 1 : LightGBM et seuil métier |
| `exemples/` | Client fictif pour essayer le modèle |
| `entrainement/` | Notebooks et code du projet 6 qui ont produit le modèle |

## Données

Les données Home Credit (Kaggle) ne sont pas publiées : ni les fichiers d'origine, ni les exemples
de clients que MLflow joint au modèle.

## Git

`main` contient la version stable. Chaque sujet est développé dans une branche courte
(`feat/...`, `fix/...`, `docs/...`), puis fusionné dans `main` par pull request.

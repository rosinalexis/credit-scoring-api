# Entraînement du modèle (projet 6)

Copie des notebooks qui ont produit le modèle de `../model/`. Ce dossier a son propre
environnement : l'API n'a pas besoin des bibliothèques d'entraînement.

| Notebook | Rôle |
|---|---|
| `01_preparation.ipynb` | Nettoyage et agrégation des 7 tables par client |
| `02_tracking.ipynb` | Suivi MLflow, découpage train/test, baselines |
| `03_modelisation.ipynb` | Comparaison de 5 modèles en validation croisée |
| `04_optimisation.ipynb` | Réglage de LightGBM et choix du seuil sur le coût métier |
| `05_registry_serving_shap.ipynb` | Model registry, serving et explication SHAP |

Les données Home Credit (Kaggle) ne sont pas publiées. Pour relancer les notebooks, il faut les
placer dans `entrainement/data/raw/`, créer `entrainement/data/processed/`, puis lancer `uv sync`
dans ce dossier. Dans le notebook 05, les sorties et le commentaire qui décrivaient des clients
individuels ont été retirés.

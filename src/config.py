"""Chemins et constantes du projet : une seule source de vérité."""

from pathlib import Path

# Racine du dépôt, calculée depuis ce fichier : marche quel que soit le dossier de lancement
ROOT_DIR = Path(__file__).resolve().parent.parent

# Graine fixe pour que les résultats soient reproductibles d'une exécution à l'autre
RANDOM_STATE = 42

# Modèle servi : copie de credit_scoring@production (version 1) du registry MLflow du projet 6
MODEL_DIR = ROOT_DIR / "model"

"""Chemins, constantes et réglages du projet : une seule source de vérité."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Racine du dépôt, calculée depuis ce fichier : marche quel que soit le dossier de lancement
ROOT_DIR = Path(__file__).resolve().parent.parent

# Graine fixe pour que les résultats soient reproductibles d'une exécution à l'autre
RANDOM_STATE = 42

# Modèle d'origine : copie de credit_scoring@production (version 1) du registry MLflow du projet 6
MLFLOW_MODEL_DIR = ROOT_DIR / "model"
# Modèle servi par l'API : le même, exporté par scripts/exporter_modele.py
MODELE_PATH = ROOT_DIR / "model_optimise" / "modele.txt"
SEUIL_PATH = ROOT_DIR / "model_optimise" / "seuil.json"

# Client inventé : exemple affiché dans Swagger, utilisé aussi par les tests et la CI
EXEMPLE_PATH = ROOT_DIR / "exemples" / "client_fictif.json"

# Données de travail, jamais dans le dépôt public (créées par scripts/preparer_donnees.py)
REFERENCE_PATH = ROOT_DIR / "data" / "reference.parquet"
TRAFIC_PATH = ROOT_DIR / "data" / "trafic.parquet"

# Champs surveillés pour le drift : les champs clés de l'API, et le score du modèle
CHAMPS_SURVEILLES = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "DAYS_BIRTH",
    "DAYS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "EXT_SOURCE_1", "EXT_SOURCE_2",
    "EXT_SOURCE_3", "proba_defaut",
]  # fmt: skip

# Features que l'API calcule elle-même (voir Client.vers_features)
COLONNES_CALCULEES = [
    "DAYS_EMPLOYED_ANOM", "DAYS_EMPLOYED_PERC", "INCOME_CREDIT_PERC", "INCOME_PER_PERSON",
    "ANNUITY_INCOME_PERC", "PAYMENT_RATE",
]  # fmt: skip

# Seuils d'alerte. Les deux premiers sont calibrés : voir docs/etude_drift.md
TAILLE_FENETRE = 2000  # nombre d'appels analysés ensemble
MIN_APPELS_DRIFT = 1000  # en dessous, les fausses alertes de drift sont trop fréquentes
SEUIL_DRIFT = 0.1  # distance de Wasserstein normalisée
SEUIL_MANQUANTS = 0.1  # écart de taux de valeurs manquantes (0,1 = 10 points)
SEUIL_ERREURS = 0.05  # part des appels qui n'ont pas reçu de score
SEUIL_P95_MS = 100  # 95 % des appels doivent répondre plus vite (mesuré : environ 2 ms)

# RGPD : durée de conservation des appels. Hypothèse à faire valider par l'entreprise.
RETENTION_JOURS = 90


class Settings(BaseSettings):
    """Réglages secrets, lus dans les variables d'environnement ou dans le fichier .env."""

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    # Une clé absente ou trop courte (devinable) empêche l'API de démarrer
    api_key: str = Field(min_length=32)
    # Connexion à la base PostgreSQL qui garde les appels
    database_url: str


@lru_cache
def get_settings() -> Settings:
    """Lit les réglages une seule fois."""
    return Settings()

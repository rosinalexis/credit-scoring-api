"""Chemins, constantes et réglages du projet : une seule source de vérité."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Racine du dépôt, calculée depuis ce fichier : marche quel que soit le dossier de lancement
ROOT_DIR = Path(__file__).resolve().parent.parent

# Graine fixe pour que les résultats soient reproductibles d'une exécution à l'autre
RANDOM_STATE = 42

# Modèle servi : copie de credit_scoring@production (version 1) du registry MLflow du projet 6
MODEL_DIR = ROOT_DIR / "model"

# Client inventé : exemple affiché dans Swagger, utilisé aussi par les tests et la CI
EXEMPLE_PATH = ROOT_DIR / "exemples" / "client_fictif.json"


class Settings(BaseSettings):
    """Réglages secrets, lus dans les variables d'environnement ou dans le fichier .env."""

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    # Une clé absente ou trop courte (devinable) empêche l'API de démarrer
    api_key: str = Field(min_length=32)


@lru_cache
def get_settings() -> Settings:
    """Lit les réglages une seule fois."""
    return Settings()

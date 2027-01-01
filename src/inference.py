"""Charge le modèle de scoring et calcule le score d'un client.

Utilisation : uv run python -m src.inference exemples/client_fictif.json
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm
import numpy as np

from src.config import MODELE_PATH, SEUIL_PATH
from src.schemas import Client


class FeaturesInvalides(ValueError):
    """Le dossier ne contient pas exactement les features attendues par le modèle."""


@dataclass
class Modele:
    """Ce qu'il faut pour scorer un client."""

    booster: lightgbm.Booster  # les arbres de décision
    features: list[str]  # leurs noms, dans l'ordre de l'entraînement
    seuil: float  # crédit refusé à partir de cette probabilité


def charger_modele() -> Modele:
    """Charge le modèle exporté par scripts/exporter_modele.py."""
    # Python lit le fichier : sous Windows, LightGBM échoue si le chemin contient un accent
    booster = lightgbm.Booster(model_str=MODELE_PATH.read_text(encoding="utf-8"))
    seuil = json.loads(SEUIL_PATH.read_text(encoding="utf-8"))["seuil"]
    return Modele(booster, booster.feature_name(), seuil)


def predire(modele: Modele, client: Client) -> dict:
    """Renvoie la probabilité de défaut et la décision pour un client."""
    features = client.vers_features()

    # Sans ce contrôle, une feature oubliée deviendrait une valeur manquante et le score serait
    # faux sans alerte
    absentes = sorted(set(modele.features) - set(features))
    inconnues = sorted(set(features) - set(modele.features))
    if absentes or inconnues:
        raise FeaturesInvalides(
            f"autres_features : {len(absentes)} absente(s) {absentes[:5]}, "
            f"{len(inconnues)} inconnue(s) {inconnues[:5]}"
        )

    # Un simple tableau d'une ligne, dans l'ordre de l'entraînement. En float64, None devient NaN.
    # Pas de DataFrame : en construire un prend plus de temps que le calcul du score.
    ligne = np.array([[features[nom] for nom in modele.features]], dtype="float64")
    # num_threads=1 : pour un seul client, répartir le calcul coûte plus cher que le faire
    proba = float(modele.booster.predict(ligne, num_threads=1)[0])
    return {
        "proba_defaut": proba,
        "decision": "refusé" if proba >= modele.seuil else "accordé",
    }


if __name__ == "__main__":
    client_lu = Client.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(predire(charger_modele(), client_lu))

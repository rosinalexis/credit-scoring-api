"""Charge le modèle de scoring et calcule le score d'un client.

Utilisation : uv run python -m src.inference exemples/client_fictif.json
"""

import sys
from pathlib import Path

import mlflow
import pandas as pd

from src.config import MODEL_DIR
from src.schemas import Client


class FeaturesInvalides(ValueError):
    """Le dossier ne contient pas exactement les features attendues par le modèle."""


def charger_modele():
    """Charge le modèle MLflow (LightGBM + seuil métier) depuis le dossier model/."""
    return mlflow.pyfunc.load_model(str(MODEL_DIR))


def predire(modele, client: Client) -> dict:
    """Renvoie la probabilité de défaut et la décision pour un client."""
    features = client.vers_features()
    attendues = modele.metadata.get_input_schema().input_names()

    # Sans ce contrôle, une feature oubliée deviendrait une valeur manquante et le score serait
    # faux sans alerte
    absentes = sorted(set(attendues) - set(features))
    inconnues = sorted(set(features) - set(attendues))
    if absentes or inconnues:
        raise FeaturesInvalides(
            f"autres_features : {len(absentes)} absente(s) {absentes[:5]}, "
            f"{len(inconnues)} inconnue(s) {inconnues[:5]}"
        )

    # columns=attendues : même ordre qu'à l'entraînement. float64 : même type, null devient NaN.
    ligne = pd.DataFrame([features], columns=attendues).astype("float64")
    resultat = modele.predict(ligne).iloc[0]
    return {
        "proba_defaut": float(resultat["proba_defaut"]),
        "decision": str(resultat["decision"]),
    }


if __name__ == "__main__":
    client_lu = Client.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(predire(charger_modele(), client_lu))

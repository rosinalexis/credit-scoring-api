"""Charge le modèle de scoring et calcule le score d'un client.

Utilisation : uv run python -m src.inference exemples/client_fictif.json
"""

import json
import sys

import mlflow
import pandas as pd

from src.config import MODEL_DIR


def charger_modele():
    """Charge le modèle MLflow (LightGBM + seuil métier) depuis le dossier model/."""
    return mlflow.pyfunc.load_model(str(MODEL_DIR))


def predire(modele, client: dict) -> dict:
    """Renvoie la probabilité de défaut et la décision pour un client."""
    features = modele.metadata.get_input_schema().input_names()

    # Une faute de frappe dans un nom serait sinon ignorée, et le score serait faux sans alerte
    inconnues = set(client) - set(features)
    if inconnues:
        raise ValueError(f"Features inconnues du modèle : {sorted(inconnues)}")

    # reindex : remet les features dans l'ordre du modèle et met NaN pour celles qui manquent.
    # LightGBM accepte les NaN ; float64 est le type utilisé à l'entraînement.
    ligne = pd.DataFrame([client]).reindex(columns=features).astype("float64")
    resultat = modele.predict(ligne).iloc[0]
    return {
        "proba_defaut": float(resultat["proba_defaut"]),
        "decision": str(resultat["decision"]),
    }


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fichier:
        client_lu = json.load(fichier)
    print(predire(charger_modele(), client_lu))

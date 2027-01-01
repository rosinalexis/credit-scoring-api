"""Exporte le modèle MLflow au format natif de LightGBM, le seul dont l'API a besoin.

À relancer après chaque changement du dossier model/ :
uv run python -m scripts.exporter_modele
"""

import json

import mlflow

from src.config import MLFLOW_MODEL_DIR, MODELE_PATH, SEUIL_PATH

if __name__ == "__main__":
    # L'enveloppe MLflow du projet 6 contient le LightGBM et le seuil métier
    enveloppe = mlflow.pyfunc.load_model(str(MLFLOW_MODEL_DIR)).unwrap_python_model()
    MODELE_PATH.parent.mkdir(exist_ok=True)
    # Python écrit le fichier : sous Windows, LightGBM échoue si le chemin contient un accent
    MODELE_PATH.write_text(
        enveloppe.modele.booster_.model_to_string(), encoding="utf-8", newline="\n"
    )
    SEUIL_PATH.write_text(json.dumps({"seuil": enveloppe.seuil}) + "\n", encoding="utf-8")
    print(f"Modèle exporté dans {MODELE_PATH.parent}, seuil {enveloppe.seuil}")

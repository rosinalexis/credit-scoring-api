"""Le modèle optimisé doit donner exactement les mêmes réponses que le modèle MLflow d'origine."""

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.config import MLFLOW_MODEL_DIR, RANDOM_STATE
from src.inference import charger_modele, predire
from src.schemas import Client


@pytest.fixture(scope="module")
def modele_origine():
    return mlflow.pyfunc.load_model(str(MLFLOW_MODEL_DIR))


def test_memes_features_et_meme_seuil(modele_origine):
    modele = charger_modele()
    assert modele.features == modele_origine.metadata.get_input_schema().input_names()
    assert modele.seuil == modele_origine.unwrap_python_model().seuil


def test_memes_scores_et_memes_decisions(modele_origine, dossier):
    """300 dossiers inventés, tirés autour de l'exemple, avec des valeurs manquantes."""
    modele = charger_modele()
    hasard = np.random.default_rng(RANDOM_STATE)
    clients = []
    for _ in range(300):
        variante = dossier | {
            "AMT_INCOME_TOTAL": float(hasard.uniform(30_000, 900_000)),
            "AMT_CREDIT": float(hasard.uniform(45_000, 2_500_000)),
            "DAYS_BIRTH": float(hasard.uniform(-25_000, -7_500)),
            "DAYS_EMPLOYED": None if hasard.random() < 0.2 else float(hasard.uniform(-7_000, 0)),
            "EXT_SOURCE_1": None if hasard.random() < 0.5 else float(hasard.random()),
            "EXT_SOURCE_2": float(hasard.random()),
            "EXT_SOURCE_3": None if hasard.random() < 0.2 else float(hasard.random()),
            "autres_features": {
                nom: None if hasard.random() < 0.3 else float(hasard.normal(0, 10))
                for nom in dossier["autres_features"]
            },
        }
        clients.append(Client(**variante))

    obtenus = pd.DataFrame([predire(modele, client) for client in clients])
    lignes = pd.DataFrame([c.vers_features() for c in clients], columns=modele.features)
    attendus = modele_origine.predict(lignes.astype("float64"))

    assert set(attendus["decision"]) == {"accordé", "refusé"}  # les deux cas sont bien testés
    assert list(obtenus["decision"]) == list(attendus["decision"])
    np.testing.assert_array_equal(obtenus["proba_defaut"], attendus["proba_defaut"])

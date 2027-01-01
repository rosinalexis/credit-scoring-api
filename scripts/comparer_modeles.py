"""Compare les façons d'exécuter le modèle : temps par client, pauses mémoire, qualité des scores.

Utilisation : uv run python -m scripts.comparer_modeles <chemin de dataset.parquet du projet 6>
"""

import cProfile
import gc
import json
import pstats
import sys
import time

import mlflow
import numpy as np
import onnxruntime
import pandas as pd
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import COLONNES_CALCULEES, MLFLOW_MODEL_DIR, RANDOM_STATE
from src.inference import charger_modele, predire
from src.schemas import Client

NOMBRE_CLIENTS = 1000


def lire_test(chemin: str) -> tuple[pd.DataFrame, pd.Series]:
    """Redonne le jeu de test du projet 6 : des clients que le modèle n'a jamais vus."""
    dataset = pd.read_parquet(chemin)
    _, test = train_test_split(
        dataset, test_size=0.2, stratify=dataset["TARGET"], random_state=RANDOM_STATE
    )
    return test, test["TARGET"]


def vers_client(ligne: pd.Series) -> Client:
    valeurs = json.loads(ligne.drop(COLONNES_CALCULEES).to_json())
    cles = [champ for champ in Client.model_fields if champ != "autres_features"]
    return Client(**{cle: valeurs.pop(cle) for cle in cles}, autres_features=valeurs)


def chronometrer(nom: str, scorer, clients: list[Client]) -> dict:
    """Score les clients un par un, comme l'API, et compte les pauses du garbage collector."""
    pauses = []

    def suivre_menage(phase, _):
        if phase == "start":
            pauses.append(-time.perf_counter())
        else:
            pauses[-1] += time.perf_counter()

    gc.callbacks.append(suivre_menage)
    durees = []
    for client in clients:
        debut = time.perf_counter()
        scorer(client)
        durees.append((time.perf_counter() - debut) * 1000)
    gc.callbacks.remove(suivre_menage)
    return {
        "variante": nom,
        "p50_ms": np.percentile(durees, 50),
        "p95_ms": np.percentile(durees, 95),
        "p99_ms": np.percentile(durees, 99),
        "max_ms": max(durees),
        "pauses_gc_20ms": sum(pause > 0.02 for pause in pauses),
    }


def cout_metier(y: pd.Series, probas: np.ndarray, seuil: float) -> float:
    """Coût du projet 6 : un défaut accordé coûte 10 fois plus qu'un bon client refusé."""
    refuse = probas >= seuil
    return (10 * ((y == 1) & ~refuse).sum() + ((y == 0) & refuse).sum()) / len(y)


if __name__ == "__main__":
    test, y = lire_test(sys.argv[1])
    modele = charger_modele()
    origine = mlflow.pyfunc.load_model(str(MLFLOW_MODEL_DIR))
    lightgbm_sklearn = origine.unwrap_python_model().modele
    X = test[modele.features].astype("float64")

    # ONNX : format d'échange, lu par un moteur optimisé. Il calcule ici en float32.
    onnx = convert_lightgbm(
        lightgbm_sklearn,
        initial_types=[("x", FloatTensorType([None, len(modele.features)]))],
        zipmap=False,
    )
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(onnx.SerializeToString(), options)

    def en_dataframe(client):
        return pd.DataFrame([client.vers_features()], columns=modele.features).astype("float64")

    def scorer_onnx(client):
        features = client.vers_features()
        ligne = np.array([[features[nom] for nom in modele.features]], dtype="float64")
        return session.run(None, {"x": ligne.astype("float32")})

    clients = [vers_client(ligne) for _, ligne in test[modele.features].head(NOMBRE_CLIENTS).iterrows()]

    print(f"=== Temps par client, sur {NOMBRE_CLIENTS} clients un par un")
    variantes = {
        "MLflow (avant)": lambda c: origine.predict(en_dataframe(c)),
        "LightGBM + DataFrame": lambda c: lightgbm_sklearn.predict_proba(en_dataframe(c)),
        "LightGBM natif (retenu)": lambda c: predire(modele, c),
        "ONNX Runtime": scorer_onnx,
    }
    temps = [chronometrer(nom, scorer, clients) for nom, scorer in variantes.items()]
    print(pd.DataFrame(temps).round(2).to_string(index=False))

    print("\n=== Où part le temps de la version MLflow (cProfile, 200 clients)")
    profil = cProfile.Profile()
    profil.enable()
    for client in clients[:200]:
        variantes["MLflow (avant)"](client)
    profil.disable()
    stats = pstats.Stats(profil)
    for (fichier, _, fonction), (_, _, _, cumule, _) in stats.stats.items():
        if (fonction == "_enforce_schema" and "mlflow" in fichier) or (
            fonction == "predict" and fichier.endswith("basic.py")
        ):
            print(f"{fonction:<16} {cumule / stats.total_tt:.0%}  ({fichier[-25:]})")

    print(f"\n=== Qualité sur les {len(X)} clients de test")
    avant = origine.predict(X)["proba_defaut"].to_numpy()
    scores = {
        "MLflow (avant)": avant,
        "LightGBM natif (retenu)": modele.booster.predict(X.to_numpy()),
        "ONNX Runtime": session.run(None, {"x": X.to_numpy("float32")})[1][:, 1],
    }
    qualite = [
        {
            "variante": nom,
            "auc": roc_auc_score(y, probas),
            "cout": cout_metier(y, probas, modele.seuil),
            "ecart_max": np.abs(probas - avant).max(),
            "decisions_changees": ((probas >= modele.seuil) != (avant >= modele.seuil)).sum(),
        }
        for nom, probas in scores.items()
    ]
    print(pd.DataFrame(qualite).to_string(index=False))

"""Envoie des dossiers à l'API pour simuler la production. L'API doit être lancée.

Utilisation : uv run python -m scripts.simuler_trafic normale
              uv run python -m scripts.simuler_trafic drift
"""

import json
import sys
from collections import Counter

import httpx2
import numpy as np
import pandas as pd

from src.config import (
    CHAMPS_SURVEILLES,
    RANDOM_STATE,
    TAILLE_FENETRE,
    TRAFIC_PATH,
    get_settings,
)

URL = "http://127.0.0.1:8000"
# Part de dossiers volontairement invalides dans chaque période
PART_INVALIDE = {"normale": 0.01, "drift": 0.08}


def charger_dossiers(periode: str) -> pd.DataFrame:
    """Première moitié des dossiers pour la période normale, seconde pour la période avec drift."""
    trafic = pd.read_parquet(TRAFIC_PATH)
    if periode == "normale":
        return trafic.head(TAILLE_FENETRE)
    dossiers = trafic.tail(TAILLE_FENETRE).copy()
    # Scénario : une crise économique. Revenus et scores externes baissent de 20 %.
    for champ in ("AMT_INCOME_TOTAL", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        dossiers[champ] *= 0.8
    return dossiers


def vers_json(ligne: pd.Series) -> dict:
    """Met un client au format de l'API : champs clés d'un côté, autres features de l'autre."""
    valeurs = json.loads(ligne.to_json())  # to_json transforme les NaN en null
    cles = [champ for champ in CHAMPS_SURVEILLES if champ != "proba_defaut"]
    return {**{cle: valeurs.pop(cle) for cle in cles}, "autres_features": valeurs}


if __name__ == "__main__":
    periode = sys.argv[1]
    dossiers = charger_dossiers(periode)
    invalides = np.random.default_rng(RANDOM_STATE).random(len(dossiers)) < PART_INVALIDE[periode]

    statuts = Counter()
    with httpx2.Client(base_url=URL, headers={"X-API-Key": get_settings().api_key}) as api:
        for (_, ligne), invalide in zip(dossiers.iterrows(), invalides, strict=True):
            dossier = vers_json(ligne)
            if invalide:
                dossier["AMT_INCOME_TOTAL"] = -1  # revenu négatif : l'API doit refuser
            statuts[api.post("/predict", json=dossier).status_code] += 1
    print(f"Période {periode} : {dict(statuts)}")

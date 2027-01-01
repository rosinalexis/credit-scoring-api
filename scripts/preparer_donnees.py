"""Prépare la référence du drift et les dossiers du trafic simulé, à partir du dataset du projet 6.

Utilisation : uv run python -m scripts.preparer_donnees <chemin de dataset.parquet>
"""

import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CHAMPS_SURVEILLES,
    COLONNES_CALCULEES,
    RANDOM_STATE,
    REFERENCE_PATH,
    TAILLE_FENETRE,
    TRAFIC_PATH,
)
from src.inference import charger_modele

TAILLE_REFERENCE = 5000

if __name__ == "__main__":
    dataset = pd.read_parquet(sys.argv[1])
    modele = charger_modele()
    features = modele.metadata.get_input_schema().input_names()

    # Même découpage qu'au projet 6 : le trafic simulé ne contient que des clients jamais vus
    train, test = train_test_split(
        dataset, test_size=0.2, stratify=dataset["TARGET"], random_state=RANDOM_STATE
    )

    # Référence : ce que le modèle a appris, et les scores qu'il donnait alors
    reference = train[features].astype("float64").sample(TAILLE_REFERENCE, random_state=RANDOM_STATE)
    # to_numpy : le modèle renvoie des lignes numérotées depuis 0, alors que celles de la référence
    # gardent leur numéro d'origine. Sans lui, pandas les apparierait mal et mettrait des NaN.
    reference["proba_defaut"] = modele.predict(reference)["proba_defaut"].to_numpy()

    # Une fenêtre pour la période normale, une pour la période avec drift
    trafic = test[features].sample(2 * TAILLE_FENETRE, random_state=RANDOM_STATE)

    REFERENCE_PATH.parent.mkdir(exist_ok=True)
    reference[CHAMPS_SURVEILLES].to_parquet(REFERENCE_PATH, index=False)
    trafic.drop(columns=COLONNES_CALCULEES).to_parquet(TRAFIC_PATH, index=False)
    print(f"Référence : {len(reference)} clients, trafic : {len(trafic)} dossiers")

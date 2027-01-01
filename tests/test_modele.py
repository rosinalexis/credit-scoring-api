"""Tests unitaires : colonnes calculées et règle de décision."""

import pytest

from src.inference import predire
from src.schemas import Client


def test_ratios(dossier):
    features = Client(**dossier).vers_features()
    assert features["PAYMENT_RATE"] == pytest.approx(25000 / 500000)
    assert features["INCOME_PER_PERSON"] == pytest.approx(180000 / 3)
    assert features["DAYS_EMPLOYED_ANOM"] == 0


def test_emploi_inconnu(dossier):
    dossier["DAYS_EMPLOYED"] = None
    features = Client(**dossier).vers_features()
    assert features["DAYS_EMPLOYED_ANOM"] == 1
    assert features["DAYS_EMPLOYED_PERC"] is None


@pytest.mark.parametrize("score_externe", [0.01, 0.3, 0.5, 0.7, 0.99])
def test_decision_suit_le_seuil(api, dossier, score_externe):
    for numero in (1, 2, 3):
        dossier[f"EXT_SOURCE_{numero}"] = score_externe
    resultat = predire(api.app.state.modele, Client(**dossier))
    assert resultat["decision"] == ("refusé" if resultat["proba_defaut"] >= 0.49 else "accordé")


def test_mauvais_score_externe_augmente_le_risque(api, dossier):
    probas = []
    for score_externe in (0.1, 0.8):
        dossier["EXT_SOURCE_2"] = dossier["EXT_SOURCE_3"] = score_externe
        probas.append(predire(api.app.state.modele, Client(**dossier))["proba_defaut"])
    assert probas[0] > probas[1]

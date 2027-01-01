"""Tests d'intégration : on appelle l'API comme le ferait le logiciel de Crédit Express."""

import pytest
from fastapi.testclient import TestClient

from src import main


def test_health_repond_sans_cle(api):
    reponse = api.get("/health", headers={"X-API-Key": ""})
    assert reponse.status_code == 200


def test_dossier_valide(api, dossier):
    reponse = api.post("/predict", json=dossier)
    assert reponse.status_code == 200
    # Score de référence de l'exemple : un changement de modèle ou de calcul fait échouer le test
    assert reponse.json()["proba_defaut"] == pytest.approx(0.450287, abs=1e-6)
    assert reponse.json()["decision"] == "accordé"


@pytest.mark.parametrize("cle", ["", "mauvaise-cle"])
def test_cle_absente_ou_fausse(api, dossier, cle):
    reponse = api.post("/predict", json=dossier, headers={"X-API-Key": cle})
    assert reponse.status_code == 401


@pytest.mark.parametrize("champ", ["AMT_INCOME_TOTAL", "DAYS_EMPLOYED", "autres_features"])
def test_champ_obligatoire_absent(api, dossier, champ):
    del dossier[champ]
    reponse = api.post("/predict", json=dossier)
    assert reponse.status_code == 422
    assert champ in reponse.text


@pytest.mark.parametrize(
    ("champ", "valeur"),
    [
        ("DAYS_BIRTH", 5 * 365),  # âge de -5 ans
        ("DAYS_BIRTH", -10 * 365),  # 10 ans
        ("AMT_INCOME_TOTAL", 0),
        ("AMT_CREDIT", -1000),
        ("EXT_SOURCE_2", 1.5),
        ("CNT_CHILDREN", 2.5),
        ("DAYS_EMPLOYED", -20000),  # en poste avant sa naissance
        ("AMT_INCOME_TOTAL", "beaucoup"),
        ("AMT_INCOME_TOTAL", "180000"),  # un nombre écrit en texte
        ("AMT_INCOME_TOTAL", None),
    ],
)
def test_valeur_hors_plage_ou_mauvais_type(api, dossier, champ, valeur):
    dossier[champ] = valeur
    assert api.post("/predict", json=dossier).status_code == 422


def test_autre_feature_absente(api, dossier):
    del dossier["autres_features"]["INST_DPD_MEAN"]
    reponse = api.post("/predict", json=dossier)
    assert reponse.status_code == 422
    assert "INST_DPD_MEAN" in reponse.text


def test_autre_feature_inconnue(api, dossier):
    dossier["autres_features"]["INST_DPD_MAEN"] = 1
    reponse = api.post("/predict", json=dossier)
    assert reponse.status_code == 422
    assert "INST_DPD_MAEN" in reponse.text


def test_valeur_inconnue_acceptee(api, dossier):
    dossier["DAYS_EMPLOYED"] = None
    dossier["EXT_SOURCE_1"] = None
    assert api.post("/predict", json=dossier).status_code == 200


def test_modele_charge_une_seule_fois(monkeypatch, dossier, api):
    chargements = []
    charger = main.charger_modele

    def compter():
        chargements.append(1)
        return charger()

    monkeypatch.setattr(main, "charger_modele", compter)
    # app.state est partagé avec la fixture api : on recharge le même modèle, sans effet sur elle
    with TestClient(main.app, headers=dict(api.headers)) as client_http:
        for _ in range(3):
            assert client_http.post("/predict", json=dossier).status_code == 200
    assert len(chargements) == 1

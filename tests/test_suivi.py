"""Tests de l'enregistrement des appels."""

from src import main
from src.stockage import enregistrer_appel


def test_appel_reussi_enregistre(api, dossier, appels_recus):
    reponse = api.post("/predict", json=dossier)
    appel = appels_recus[-1]
    assert appel["statut"] == 200
    assert appel["proba_defaut"] == reponse.json()["proba_defaut"]
    assert appel["entree"] == dossier
    assert 0 < appel["inference_ms"] < appel["duree_ms"]


def test_dossier_invalide_enregistre_sans_ses_valeurs(api, dossier, appels_recus):
    dossier["AMT_INCOME_TOTAL"] = -98765
    api.post("/predict", json=dossier)
    appel = appels_recus[-1]
    assert appel["statut"] == 422
    assert "AMT_INCOME_TOTAL" in appel["erreur"]
    assert "98765" not in str(appel)


def test_erreur_imprevue_donne_500_et_reste_tracee(api, dossier, appels_recus, monkeypatch):
    def echouer(modele, client):
        raise RuntimeError("panne du modèle")

    monkeypatch.setattr(main, "predire", echouer)
    reponse = api.post("/predict", json=dossier)
    assert reponse.status_code == 500
    assert "panne" not in reponse.text  # le détail reste dans les logs
    assert appels_recus[-1]["erreur"] == "RuntimeError"


def test_health_non_enregistre(api, appels_recus):
    avant = len(appels_recus)
    api.get("/health")
    assert len(appels_recus) == avant


def test_base_en_panne_signalee_sans_erreur(api, caplog):
    enregistrer_appel(api.app.state.base, {"statut": 200, "duree_ms": 12.0, "entree": {"a": 1}})
    assert "appel non enregistré en base" in caplog.text

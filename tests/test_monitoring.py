"""Tests de l'analyse automatique, sur des données fabriquées dont on connaît la réponse."""

import numpy as np
import pandas as pd
import pytest

from src.config import CHAMPS_SURVEILLES
from src.monitoring import (
    analyser_drift,
    assez_pour_drift,
    calculer_indicateurs,
    decouper_fenetres,
    lister_alertes,
)


def fabriquer_appels(nombre: int, graine: int) -> pd.DataFrame:
    hasard = np.random.default_rng(graine)
    appels = pd.DataFrame({champ: hasard.normal(size=nombre) for champ in CHAMPS_SURVEILLES})
    return appels.assign(statut=200, duree_ms=20.0, inference_ms=15.0, decision="accordé")


@pytest.fixture
def reference() -> pd.DataFrame:
    return fabriquer_appels(5000, graine=1)


@pytest.fixture
def fenetre() -> pd.DataFrame:
    return fabriquer_appels(2000, graine=2)


def test_aucune_alerte_sans_changement(reference, fenetre):
    drift, _ = analyser_drift(reference, fenetre)
    assert lister_alertes(calculer_indicateurs(fenetre), drift) == []


def test_drift_trouve_sur_le_seul_champ_modifie(reference, fenetre):
    fenetre["AMT_CREDIT"] += 0.5
    drift, _ = analyser_drift(reference, fenetre)
    assert list(drift.index[drift["drift"]]) == ["AMT_CREDIT"]


def test_valeurs_manquantes_en_hausse_signalees(reference, fenetre):
    fenetre.loc[:399, "EXT_SOURCE_1"] = np.nan  # 20 % de valeurs manquantes
    drift, _ = analyser_drift(reference, fenetre)
    assert drift.loc["EXT_SOURCE_1", "drift"]


def test_alertes_erreurs_et_latence(fenetre):
    fenetre.loc[:199, "statut"] = 422  # 10 % d'erreurs
    fenetre.loc[200:399, "duree_ms"] = 900.0  # plus de 5 % d'appels lents
    alertes = lister_alertes(calculer_indicateurs(fenetre), drift=None)
    assert len(alertes) == 2


def test_fenetres_et_taille_minimale():
    fenetres = decouper_fenetres(fabriquer_appels(4500, graine=3))
    assert [len(f) for f in fenetres] == [500, 2000, 2000]
    assert [bool(assez_pour_drift(f)) for f in fenetres] == [False, True, True]

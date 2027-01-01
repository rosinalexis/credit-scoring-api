"""Analyse des appels enregistrés : drift, erreurs, latence. Utilisé par le script et le dashboard."""

import pandas as pd
import psycopg
from evidently import Report
from evidently.presets import DataDriftPreset
from psycopg import sql

from src.config import (
    CHAMPS_SURVEILLES,
    MIN_APPELS_DRIFT,
    SEUIL_DRIFT,
    SEUIL_ERREURS,
    SEUIL_MANQUANTS,
    SEUIL_P95_MS,
    TAILLE_FENETRE,
)


def charger_appels(database_url: str, nombre: int) -> pd.DataFrame:
    """Lit les derniers appels, du plus ancien au plus récent, avec leurs champs surveillés."""
    # ->> lit une valeur dans la colonne JSONB, sous forme de texte ; ::float la convertit
    champs = sql.SQL(", ").join(
        sql.SQL("(entree->>{})::float AS {}").format(sql.Literal(champ), sql.Identifier(champ))
        for champ in CHAMPS_SURVEILLES
        if champ != "proba_defaut"
    )
    requete = sql.SQL(
        "SELECT date, statut, duree_ms, inference_ms, proba_defaut, decision, erreur, {} "
        "FROM appels ORDER BY id DESC LIMIT {}"
    ).format(champs, sql.Literal(nombre))
    with psycopg.connect(database_url) as connexion:
        curseur = connexion.execute(requete)
        colonnes = [colonne.name for colonne in curseur.description]
        appels = pd.DataFrame(curseur.fetchall(), columns=colonnes)
    numeriques = ["inference_ms", *CHAMPS_SURVEILLES]
    appels[numeriques] = appels[numeriques].astype("float64")
    return appels.iloc[::-1].reset_index(drop=True)


def decouper_fenetres(appels: pd.DataFrame) -> list[pd.DataFrame]:
    """Découpe les appels en fenêtres de TAILLE_FENETRE, la plus récente en dernier."""
    fin = len(appels)
    fenetres = [appels.iloc[max(0, f - TAILLE_FENETRE) : f] for f in range(fin, 0, -TAILLE_FENETRE)]
    return fenetres[::-1]


def calculer_indicateurs(fenetre: pd.DataFrame) -> dict:
    """Résume le fonctionnement de l'API sur une fenêtre."""
    reussis = fenetre[fenetre["statut"] == 200]
    return {
        "appels": len(fenetre),
        "taux_erreur": 1 - len(reussis) / len(fenetre),
        "p50_ms": reussis["duree_ms"].quantile(0.50),
        "p95_ms": reussis["duree_ms"].quantile(0.95),
        "inference_p50_ms": reussis["inference_ms"].quantile(0.50),
        "proba_moyenne": reussis["proba_defaut"].mean(),
        "taux_refus": (reussis["decision"] == "refusé").mean(),
    }


def analyser_drift(reference: pd.DataFrame, fenetre: pd.DataFrame) -> tuple[pd.DataFrame, Report]:
    """Compare chaque champ surveillé à la référence. Renvoie un tableau et le rapport Evidently."""
    production = fenetre.loc[fenetre["statut"] == 200, CHAMPS_SURVEILLES]
    rapport = Report([DataDriftPreset(num_method="wasserstein", num_threshold=SEUIL_DRIFT)])
    resultat = rapport.run(production, reference[CHAMPS_SURVEILLES])

    # Le premier élément est le total ; les suivants donnent la distance de chaque champ
    distances = {
        mesure["config"]["column"]: float(mesure["value"])
        for mesure in resultat.dict()["metrics"][1:]
    }
    tableau = pd.DataFrame({
        "distance": pd.Series(distances),
        "mediane_reference": reference[CHAMPS_SURVEILLES].median(),
        "mediane_production": production.median(),
        # Evidently ignore les valeurs manquantes : on compare leur taux nous-mêmes
        "ecart_manquants": production.isna().mean() - reference[CHAMPS_SURVEILLES].isna().mean(),
    }).loc[CHAMPS_SURVEILLES]
    tableau["drift"] = (tableau["distance"] >= SEUIL_DRIFT) | (
        tableau["ecart_manquants"].abs() >= SEUIL_MANQUANTS
    )
    return tableau, resultat


def assez_pour_drift(fenetre: pd.DataFrame) -> bool:
    """Indique s'il y a assez d'appels réussis pour que l'analyse du drift soit fiable."""
    return (fenetre["statut"] == 200).sum() >= MIN_APPELS_DRIFT


def lister_alertes(indicateurs: dict, drift: pd.DataFrame | None) -> list[str]:
    """Compare les mesures aux seuils et renvoie les alertes, en clair."""
    alertes = []
    if indicateurs["taux_erreur"] >= SEUIL_ERREURS:
        alertes.append(f"Taux d'erreur de {indicateurs['taux_erreur']:.1%} "
                       f"(seuil {SEUIL_ERREURS:.0%})")  # fmt: skip
    if indicateurs["p95_ms"] >= SEUIL_P95_MS:
        alertes.append(f"Latence p95 de {indicateurs['p95_ms']:.0f} ms (seuil {SEUIL_P95_MS} ms)")
    if drift is not None and drift["drift"].any():
        alertes.append("Drift sur : " + ", ".join(drift.index[drift["drift"]]))
    return alertes

"""Analyse automatique des appels enregistrés, fenêtre par fenêtre.

Utilisation : uv run python -m scripts.analyser
Se termine avec le code 1 si la dernière fenêtre a une alerte : un planificateur de tâches peut
ainsi prévenir quelqu'un.
"""

import sys

import pandas as pd

from src.config import REFERENCE_PATH, ROOT_DIR, TAILLE_FENETRE, get_settings
from src.monitoring import (
    analyser_drift,
    assez_pour_drift,
    calculer_indicateurs,
    charger_appels,
    decouper_fenetres,
    lister_alertes,
)

RAPPORT_HTML = ROOT_DIR / "reports" / "drift.html"

if __name__ == "__main__":
    reference = pd.read_parquet(REFERENCE_PATH)
    appels = charger_appels(get_settings().database_url, nombre=5 * TAILLE_FENETRE)
    if appels.empty:
        sys.exit("Aucun appel enregistré.")

    for fenetre in decouper_fenetres(appels):
        print(f"\n=== Du {fenetre['date'].min():%d/%m %H:%M} au {fenetre['date'].max():%d/%m %H:%M}")
        indicateurs = calculer_indicateurs(fenetre)
        print(pd.Series(indicateurs).round(3).to_string())

        drift = None
        if assez_pour_drift(fenetre):
            drift, rapport = analyser_drift(reference, fenetre)
            print(drift.round(3).to_string())
            RAPPORT_HTML.parent.mkdir(exist_ok=True)
            rapport.save_html(str(RAPPORT_HTML))  # remplacé à chaque tour : reste le dernier
        else:
            print("Pas assez d'appels pour analyser le drift.")

        alertes = lister_alertes(indicateurs, drift)
        print("ALERTES :" if alertes else "Aucune alerte.", *alertes, sep="\n  ")

    sys.exit(1 if alertes else 0)

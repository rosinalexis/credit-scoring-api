"""Dashboard de suivi de l'API.

Lancement : uv run streamlit run src/dashboard.py
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Streamlit lance ce fichier seul : on ajoute la racine du dépôt pour importer src
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import REFERENCE_PATH, SEUIL_DRIFT, SEUIL_P95_MS, TAILLE_FENETRE, get_settings
from src.monitoring import (
    analyser_drift,
    assez_pour_drift,
    calculer_indicateurs,
    charger_appels,
    decouper_fenetres,
    lister_alertes,
)

NOMBRE_FENETRES = 5  # nombre de fenêtres proposées dans la liste


@st.cache_data(ttl=60)  # relit la base au plus une fois par minute
def lire_appels() -> pd.DataFrame:
    return charger_appels(get_settings().database_url, NOMBRE_FENETRES * TAILLE_FENETRE)


@st.cache_data
def calculer_drift(reference: pd.DataFrame, fenetre: pd.DataFrame) -> pd.DataFrame:
    return analyser_drift(reference, fenetre)[0]


def nommer(fenetre: pd.DataFrame) -> str:
    return f"{fenetre['date'].min():%d/%m %H:%M:%S} → {fenetre['date'].max():%d/%m %H:%M:%S}"


def comparer_distributions(reference: pd.Series, production: pd.Series, titre: str) -> alt.Chart:
    """Superpose deux histogrammes, en part de clients pour comparer des groupes inégaux."""
    intervalles = pd.cut(pd.concat([reference, production]), bins=25).cat.categories
    barres = pd.concat([
        pd.DataFrame({
            "valeur": intervalles.mid,
            "part": pd.cut(valeurs, bins=intervalles).value_counts(normalize=True, sort=False)
            .to_numpy(),
            "groupe": groupe,
        })
        for groupe, valeurs in (("Référence", reference), ("Production", production))
    ])  # fmt: skip
    return (
        alt.Chart(barres)
        .mark_line(interpolate="step", strokeWidth=2)
        .encode(
            x=alt.X("valeur:Q", title=titre),
            y=alt.Y("part:Q", title="Part des clients", axis=alt.Axis(format="%")),
            color=alt.Color(
                "groupe:N", title=None,
                scale=alt.Scale(domain=["Référence", "Production"], range=["#8a8f98", "#d9480f"]),
            ),
        )
    )  # fmt: skip


st.set_page_config(page_title="Suivi du scoring", layout="wide")
st.title("Suivi de l'API de scoring")

appels = lire_appels()
if appels.empty:
    st.info("Aucun appel enregistré. Lancer l'API puis scripts/simuler_trafic.py.")
    st.stop()

reference = pd.read_parquet(REFERENCE_PATH)
# La plus récente en premier. La liste affiche les noms, qui donnent ensuite la fenêtre choisie.
fenetres = {nommer(f): f for f in reversed(decouper_fenetres(appels))}
fenetre = fenetres[st.selectbox(f"Fenêtre de {TAILLE_FENETRE} appels", fenetres)]
reussis = fenetre[fenetre["statut"] == 200]

indicateurs = calculer_indicateurs(fenetre)
drift = calculer_drift(reference, fenetre) if assez_pour_drift(fenetre) else None

alertes = lister_alertes(indicateurs, drift)
for alerte in alertes:
    st.error(alerte)
if not alertes:
    st.success("Aucune alerte sur cette fenêtre.")

colonnes = st.columns(5)
colonnes[0].metric("Appels", indicateurs["appels"])
colonnes[1].metric("Taux d'erreur", f"{indicateurs['taux_erreur']:.1%}")
colonnes[2].metric("Latence p50", f"{indicateurs['p50_ms']:.0f} ms")
colonnes[3].metric("Latence p95", f"{indicateurs['p95_ms']:.0f} ms")
colonnes[4].metric("Crédits refusés", f"{indicateurs['taux_refus']:.1%}")

gauche, droite = st.columns(2)
with gauche:
    st.subheader("Distribution des scores")
    st.altair_chart(comparer_distributions(
        reference["proba_defaut"], reussis["proba_defaut"], "Probabilité de défaut"
    ))  # fmt: skip
with droite:
    st.subheader("Temps de réponse")
    latence = (
        alt.Chart(reussis[["duree_ms"]])
        .mark_bar(color="#3b5bdb")
        .encode(
            x=alt.X("duree_ms:Q", bin=alt.Bin(maxbins=50), title="Durée (ms)"),
            y=alt.Y("count()", title="Nombre d'appels"),
        )
    )
    st.altair_chart(latence)
    st.caption(f"Dont {indicateurs['inference_p50_ms']:.0f} ms d'inférence (p50). "
               f"Alerte si le p95 dépasse {SEUIL_P95_MS} ms.")  # fmt: skip

st.subheader("Drift par rapport aux clients d'entraînement")
if drift is None:
    st.warning("Pas assez d'appels réussis pour une analyse fiable.")
else:
    st.caption(f"Alerte si la distance atteint {SEUIL_DRIFT}.")
    st.dataframe(drift.sort_values("distance", ascending=False).round(3))
    champ = st.selectbox("Comparer un champ", drift["distance"].sort_values(ascending=False).index)
    st.altair_chart(comparer_distributions(reference[champ], reussis[champ], champ))

erreurs = fenetre.loc[fenetre["erreur"].notna(), "erreur"].value_counts()
if not erreurs.empty:
    st.subheader("Causes des erreurs")
    st.dataframe(erreurs.rename("nombre"))

"""Garde une trace de chaque appel à /predict : une ligne de log JSON et une ligne en base."""

import json
import logging

from psycopg import Error
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from src.config import get_settings

journal = logging.getLogger("api.suivi")
journal.setLevel(logging.INFO)
journal.addHandler(logging.StreamHandler())  # vers la console, que Docker récupère

CREER_TABLE = """
CREATE TABLE IF NOT EXISTS appels (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    date          TIMESTAMPTZ NOT NULL DEFAULT now(),
    statut        INTEGER NOT NULL,      -- code HTTP
    duree_ms      DOUBLE PRECISION NOT NULL,  -- temps total dans l'API
    inference_ms  DOUBLE PRECISION,      -- temps passé à calculer le score
    entree        JSONB,                 -- dossier reçu, seulement s'il est valide
    proba_defaut  DOUBLE PRECISION,
    decision      TEXT,
    erreur        TEXT                   -- cause du refus, sans les valeurs reçues
);
CREATE INDEX IF NOT EXISTS appels_date ON appels (date);
"""

# Les %(nom)s sont remplis par psycopg, jamais par nous : pas d'injection SQL possible
AJOUTER_APPEL = """
INSERT INTO appels (statut, duree_ms, inference_ms, entree, proba_defaut, decision, erreur)
VALUES (%(statut)s, %(duree_ms)s, %(inference_ms)s, %(entree)s, %(proba_defaut)s,
        %(decision)s, %(erreur)s)
"""


def journaliser_erreur(message: str, erreur: Exception) -> None:
    """Écrit une erreur en JSON dans les logs, avec sa trace complète."""
    journal.error(json.dumps({"evenement": message, "erreur": str(erreur)}, ensure_ascii=False),
                  exc_info=erreur)  # fmt: skip


def ouvrir_base() -> ConnectionPool:
    """Ouvre quelques connexions réutilisées par tous les appels (en ouvrir une est lent)."""
    # timeout : si la base est en panne, on abandonne l'enregistrement après 2 secondes
    return ConnectionPool(get_settings().database_url, min_size=1, max_size=5, timeout=2, open=True)


def creer_table(base: ConnectionPool) -> None:
    """Crée la table au premier démarrage. Une base en panne n'empêche pas l'API de démarrer."""
    try:
        with base.connection() as connexion:
            connexion.execute(CREER_TABLE)
    except Error as erreur:
        journaliser_erreur("base injoignable au démarrage", erreur)


def enregistrer_appel(base: ConnectionPool, appel: dict) -> None:
    """Enregistre un appel. Un échec est signalé dans les logs, sans gêner l'API."""
    colonnes = ["statut", "duree_ms", "inference_ms", "entree", "proba_defaut", "decision", "erreur"]
    ligne = {colonne: appel.get(colonne) for colonne in colonnes}

    # Le dossier du client reste en base : pas de données personnelles dans les logs
    journal.info(json.dumps(
        {"evenement": "appel", **{c: v for c, v in ligne.items() if c != "entree"}},
        ensure_ascii=False,
    ))  # fmt: skip

    if ligne["entree"] is not None:
        ligne["entree"] = Jsonb(ligne["entree"])
    try:
        with base.connection() as connexion:
            connexion.execute(AJOUTER_APPEL, ligne)
    except Error as erreur:
        journaliser_erreur("appel non enregistré en base", erreur)

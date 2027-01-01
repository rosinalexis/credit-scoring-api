"""Supprime les appels plus vieux que la durée de conservation (RGPD).

Utilisation : uv run python -m scripts.purger_appels
"""

import psycopg

from src.config import RETENTION_JOURS, get_settings

if __name__ == "__main__":
    with psycopg.connect(get_settings().database_url) as connexion:
        curseur = connexion.execute(
            "DELETE FROM appels WHERE date < now() - make_interval(days => %s)", [RETENTION_JOURS]
        )
        print(f"{curseur.rowcount} appel(s) de plus de {RETENTION_JOURS} jours supprimé(s)")

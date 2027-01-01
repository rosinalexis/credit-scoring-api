"""Éléments partagés par tous les tests (pytest charge ce fichier automatiquement)."""

import json
import os

import pytest
from fastapi.testclient import TestClient

from src import main
from src.config import EXEMPLE_PATH

CLE_TEST = "cle-de-test-assez-longue-pour-etre-acceptee"
# Passe avant celle du .env : les tests ne dépendent pas de la machine
os.environ["API_KEY"] = CLE_TEST
# Aucune base à cette adresse : les tests tournent sans PostgreSQL, et vérifient au passage que
# l'API démarre même si la base est en panne. La vraie base est testée par verifier_image.sh.
os.environ["DATABASE_URL"] = "postgresql://test:test@127.0.0.1:1/test"


@pytest.fixture(scope="session")
def appels_recus() -> list[dict]:
    """Les appels que l'API aurait écrits en base pendant les tests."""
    return []


@pytest.fixture(scope="session")
def api(appels_recus):
    """L'API démarrée une fois pour tous les tests. Le with déclenche le chargement du modèle."""
    with pytest.MonkeyPatch.context() as remplacement:
        remplacement.setattr(
            main, "enregistrer_appel", lambda base, appel: appels_recus.append(appel)
        )
        with TestClient(main.app, headers={"X-API-Key": CLE_TEST}) as client_http:
            yield client_http


@pytest.fixture
def dossier() -> dict:
    """Un dossier valide et complet, relu pour chaque test : un test peut le modifier."""
    return json.loads(EXEMPLE_PATH.read_text(encoding="utf-8"))

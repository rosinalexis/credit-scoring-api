"""Éléments partagés par tous les tests (pytest charge ce fichier automatiquement)."""

import json
import os

import pytest
from fastapi.testclient import TestClient

from src.config import EXEMPLE_PATH
from src.main import app

CLE_TEST = "cle-de-test-assez-longue-pour-etre-acceptee"
# Passe avant celle du .env : les tests ne dépendent pas de la machine
os.environ["API_KEY"] = CLE_TEST


@pytest.fixture(scope="session")
def api():
    """L'API démarrée une fois pour tous les tests. Le with déclenche le chargement du modèle."""
    with TestClient(app, headers={"X-API-Key": CLE_TEST}) as client_http:
        yield client_http


@pytest.fixture
def dossier() -> dict:
    """Un dossier valide et complet, relu pour chaque test : un test peut le modifier."""
    return json.loads(EXEMPLE_PATH.read_text(encoding="utf-8"))

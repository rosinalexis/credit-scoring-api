"""L'API de scoring.

Lancement en local : uv run uvicorn src.main:app
"""

import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from src.config import get_settings
from src.inference import FeaturesInvalides, charger_modele, predire
from src.schemas import Client, Prediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Exécuté une seule fois, au démarrage.

    Le modèle est gardé en mémoire et réutilisé par toutes les requêtes. Si la clé d'API ou le
    modèle manque, l'API refuse de démarrer au lieu d'échouer à la première requête.
    """
    get_settings()
    app.state.modele = charger_modele()
    yield


app = FastAPI(
    title="API de scoring crédit",
    description="Calcule la probabilité de défaut d'un client et la décision de crédit.\n\n"
    "**Authentification** : envoyer la clé d'API dans l'en-tête `X-API-Key`.",
    version="1.0.0",
    lifespan=lifespan,
)

# auto_error=False : c'est notre code qui répond, avec un message en français
en_tete_cle_api = APIKeyHeader(name="X-API-Key", auto_error=False)


def verifier_cle_api(cle: Annotated[str | None, Security(en_tete_cle_api)]) -> None:
    """Refuse la requête si la clé est absente ou fausse."""
    # compare_digest prend le même temps quelle que soit l'erreur : on ne peut pas deviner la clé
    # caractère par caractère en chronométrant les réponses
    if cle is None or not secrets.compare_digest(cle.encode(), get_settings().api_key.encode()):
        raise HTTPException(401, "Clé d'API absente ou invalide.")


@app.get("/health", summary="Vérifier que l'API répond")
def sante() -> dict[str, str]:
    """Sans authentification : utilisé par Docker et par la CI."""
    return {"statut": "ok"}


@app.post(
    "/predict",
    summary="Calculer le score d'un client",
    dependencies=[Depends(verifier_cle_api)],
    responses={
        401: {"description": "Clé d'API absente ou invalide."},
        422: {"description": "Dossier incomplet, valeur hors plage ou mauvais type."},
    },
)
def scorer(client: Client, request: Request) -> Prediction:
    """Renvoie la probabilité de défaut, et refuse le crédit à partir du seuil métier de 0,49."""
    try:
        return Prediction(**predire(request.app.state.modele, client))
    except FeaturesInvalides as erreur:
        raise HTTPException(422, str(erreur)) from erreur

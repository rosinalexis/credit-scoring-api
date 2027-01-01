"""L'API de scoring.

Lancement en local : uv run uvicorn src.main:app
"""

import secrets
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.background import BackgroundTask

from src.config import get_settings
from src.inference import FeaturesInvalides, charger_modele, predire
from src.schemas import Client, Prediction
from src.stockage import creer_table, enregistrer_appel, journaliser_erreur, ouvrir_base


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Exécuté une seule fois, au démarrage.

    Le modèle est gardé en mémoire et réutilisé par toutes les requêtes. Si la clé d'API ou le
    modèle manque, l'API refuse de démarrer au lieu d'échouer à la première requête.
    """
    get_settings()
    app.state.modele = charger_modele()
    app.state.base = ouvrir_base()
    creer_table(app.state.base)
    yield
    app.state.base.close()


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


@app.middleware("http")
async def suivre_appel(request: Request, call_next):
    """Chronomètre chaque appel à /predict et l'enregistre, qu'il réussisse ou non."""
    if request.url.path != "/predict":
        return await call_next(request)

    request.state.suivi = {}  # complété par la route ou par le traitement des erreurs
    debut = time.perf_counter()
    try:
        reponse = await call_next(request)
    # Erreur imprévue, quelle qu'elle soit : on la garde, et l'appelant reçoit un code 500
    except Exception as erreur:  # noqa: BLE001
        journaliser_erreur("erreur imprévue", erreur)
        request.state.suivi["erreur"] = type(erreur).__name__
        reponse = JSONResponse({"detail": "Erreur interne."}, status_code=500)

    appel = {
        "statut": reponse.status_code,
        "duree_ms": (time.perf_counter() - debut) * 1000,
        **request.state.suivi,
    }
    # BackgroundTask : enregistré après l'envoi de la réponse, le client n'attend pas la base
    reponse.background = BackgroundTask(enregistrer_appel, request.app.state.base, appel)
    return reponse


@app.exception_handler(RequestValidationError)
async def dossier_invalide(request: Request, erreur: RequestValidationError):
    """Garde les champs en cause, sans leurs valeurs, puis renvoie la réponse 422 habituelle."""
    champs = {".".join(str(partie) for partie in e["loc"][1:]) for e in erreur.errors()}
    if request.url.path == "/predict":
        request.state.suivi["erreur"] = "champs invalides : " + ", ".join(sorted(champs))[:500]
    return await request_validation_exception_handler(request, erreur)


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
    debut = time.perf_counter()
    try:
        resultat = predire(request.app.state.modele, client)
    except FeaturesInvalides as erreur:
        request.state.suivi["erreur"] = str(erreur)
        raise HTTPException(422, str(erreur)) from erreur
    request.state.suivi.update(
        inference_ms=(time.perf_counter() - debut) * 1000, entree=client.model_dump(), **resultat
    )
    return Prediction(**resultat)

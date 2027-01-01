# Image de l'API : Python 3.12 minimal, dépendances figées par uv.lock
FROM python:3.12-slim

# libgomp1 : bibliothèque de calcul parallèle dont LightGBM a besoin, absente de l'image slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /bin/uv

WORKDIR /app

# Dépendances avant le code : Docker les garde en cache tant que uv.lock ne change pas
COPY pyproject.toml uv.lock ./
# --no-dev : ni pytest ni ruff en production
RUN uv sync --locked --no-dev --no-cache

COPY src ./src
COPY model_optimise ./model_optimise
COPY exemples ./exemples

# L'API ne tourne pas en root : une faille donnerait moins de droits à un attaquant
RUN useradd --create-home api
USER api

EXPOSE 8000

# Docker appelle /health régulièrement. Pas de curl dans l'image slim : Python fait la requête.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD .venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# 0.0.0.0 : écoute sur toutes les interfaces, sinon l'API serait injoignable hors du conteneur
CMD [".venv/bin/uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]

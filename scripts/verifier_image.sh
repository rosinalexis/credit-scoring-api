#!/usr/bin/env bash
# Lance une image Docker de l'API, attend qu'elle réponde, puis lui demande un score.
# Utilisation : bash scripts/verifier_image.sh <image>
set -euo pipefail

# Clé aléatoire, utilisée pour cette vérification puis oubliée : aucun secret à stocker
CLE=$(openssl rand -hex 32)
URL=http://127.0.0.1:8018

CONTENEUR=$(docker run -d -p 127.0.0.1:8018:8000 -e API_KEY="$CLE" "$1")
# Exécuté à la sortie, même en cas d'échec : affiche les logs et supprime le conteneur
trap 'docker logs "$CONTENEUR"; docker rm -f "$CONTENEUR" > /dev/null' EXIT

for _ in $(seq 1 30); do
  curl -sf "$URL/health" && break
  sleep 1
done

# -f : curl échoue, et donc le pipeline aussi, si l'API ne répond pas 200
curl -sf -X POST "$URL/predict" -H "X-API-Key: $CLE" -H "Content-Type: application/json" \
  -d @exemples/client_fictif.json
echo

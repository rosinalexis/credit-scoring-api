#!/usr/bin/env bash
# Lance une image Docker de l'API avec sa base, lui demande un score, puis vérifie que l'appel
# a été enregistré.
# Utilisation : bash scripts/verifier_image.sh <image>
set -euo pipefail

# Valeurs aléatoires, utilisées pour cette vérification puis oubliées : aucun secret à stocker
API_KEY=$(openssl rand -hex 32)
POSTGRES_PASSWORD=$(openssl rand -hex 32)
export API_KEY POSTGRES_PASSWORD
# Nom et ports à part, pour ne pas toucher à une API déjà lancée sur la machine
export API_IMAGE=$1 COMPOSE_PROJECT_NAME=verification API_PORT=8018 DB_PORT=5434

# Exécuté à la sortie, même en cas d'échec : affiche les logs, supprime conteneurs et volume
trap 'docker compose logs api; docker compose down --volumes' EXIT

# --wait : attend que la base et l'API se déclarent prêtes (healthcheck)
docker compose up -d --no-build --wait

# -f : curl échoue, et donc le pipeline aussi, si l'API ne répond pas 200
curl -sf -X POST http://127.0.0.1:8018/predict -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" -d @exemples/client_fictif.json
echo

sleep 1 # l'enregistrement se fait juste après la réponse
NOMBRE=$(docker compose exec -T db psql -U scoring -Atc "SELECT count(*) FROM appels WHERE statut = 200")
echo "Appels enregistrés : $NOMBRE"
test "$NOMBRE" = 1

#!/usr/bin/env bash
# on the VPS: pull the latest code and rebuild the app container
set -euo pipefail
cd "$(dirname "$0")"
git pull --ff-only
docker compose up -d --build
docker image prune -f
docker compose ps

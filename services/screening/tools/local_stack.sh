#!/usr/bin/env bash
# Start the local screening stack: MongoDB (replica set with Atlas Search), the careers API with screening on,
# the screening worker, and the portal. Logs go to .data/logs/. Stop everything with: tools/local_stack.sh stop
#
#   tools/local_stack.sh            # start, with demo sign-in (no Clerk keys needed)
#   tools/local_stack.sh stop       # stop the API, worker and portal (MongoDB keeps running)
#
# Needs: Docker (or Colima), uv, a Python environment with the backend's requirements (BACKEND_PYTHON, default
# python3) and Node. The default version, v1-demo, answers the agents' questions from the recorded run under
# .data/replay; then load the demo data with tools/seed_demo.py.
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
SVC=$REPO/services/screening
LOGS=$SVC/.data/logs
PIDS=$SVC/.data/pids
mkdir -p "$LOGS" "$PIDS"

if [[ "${1:-}" == "stop" ]]; then
  for f in "$PIDS"/*.pid; do [[ -f $f ]] && kill "$(cat "$f")" 2>/dev/null || true; rm -f "$f"; done
  echo "stopped"; exit 0
fi

export MONGODB_URI="mongodb://localhost:27017/?directConnection=true"
export MONGODB_DATABASE="${MONGODB_DATABASE:-career_portal}"
export SCREENING_ENV=local SCREENING_ENABLED=true DJANGO_DEBUG=true CAREERS_DEV_AUTH=true
export DJANGO_SECRET_KEY="${DJANGO_SECRET_KEY:-local-only}"
export RESUME_LOCAL_ROOT="$REPO/backend/var"
BACKEND_PYTHON=${BACKEND_PYTHON:-python3}

docker compose up -d mongo >/dev/null
until [[ "$(docker inspect -f '{{.State.Health.Status}}' careers-mongo 2>/dev/null)" == healthy ]]; do sleep 2; done

(cd backend && "$BACKEND_PYTHON" manage.py ensure_indexes >/dev/null)
(cd "$SVC" && uv run python -m screening.versions show | grep -q '"active": null' \
  && uv run python -m screening.versions bootstrap v1-off && uv run python -m screening.versions dev-activate "${SCREENING_VERSION:-v1-demo}") || true

(cd backend && nohup "$BACKEND_PYTHON" manage.py runserver 8000 >"$LOGS/api.log" 2>&1 & echo $! >"$PIDS/api.pid")
(cd "$SVC" && SCREENING_VERSION="${SCREENING_VERSION:-v1-demo}" nohup uv run python -m screening.worker \
  >"$LOGS/worker.log" 2>&1 & echo $! >"$PIDS/worker.pid")
(cd frontend && VITE_DEMO_AUTH=true nohup npm run dev -- --port 5173 >"$LOGS/portal.log" 2>&1 & echo $! >"$PIDS/portal.pid")
echo "portal: http://localhost:5173 (demo sign-in)"
echo "api: http://localhost:8000/api/v1/  worker log: $LOGS/worker.log"

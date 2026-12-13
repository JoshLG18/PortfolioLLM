#!/usr/bin/env bash
# Runs all four processes; if any one dies the container exits so the Space restarts it.
set -u

# Each service is a package named `app`, so each runs from its own directory.
serve() { (cd "/srv/services/$1" && exec uvicorn app.main:app --host 127.0.0.1 --port "$2") & }

# The ingestion service notifies search, and search calls generation, over localhost.
export SEARCH_SERVICE_URL=http://127.0.0.1:8002 GENERATION_SERVICE_URL=http://127.0.0.1:8003

serve ingestion 8001
serve search 8002
serve generation 8003

(cd /srv/frontend && exec node node_modules/next/dist/bin/next start -p "${PORT:-7860}" -H 0.0.0.0) &

wait -n
echo "a process exited; stopping the container" >&2
kill 0
exit 1

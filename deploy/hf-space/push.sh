#!/usr/bin/env bash
# Publish the backend to a (free) Gradio-SDK Hugging Face Space.
#   usage: deploy/hf-space/push.sh https://huggingface.co/spaces/<user>/<space>
set -euo pipefail

SPACE_URL="${1:?usage: push.sh <space git url>}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp "$ROOT"/deploy/hf-space/{app.py,requirements.txt,README.md} "$STAGE/"
mkdir "$STAGE/services"
for s in ingestion search generation gateway; do
  rsync -a --exclude tests --exclude __pycache__ --exclude Dockerfile "$ROOT/services/$s" "$STAGE/services/"
done

cd "$STAGE"
git init -q -b main && git add -A && git commit -qm "Deploy"
git push --force "$SPACE_URL" main

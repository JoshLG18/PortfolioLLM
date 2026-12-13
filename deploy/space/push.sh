#!/usr/bin/env bash
# Publish this repo to a Hugging Face Space. A Space needs Dockerfile + README.md (with the YAML
# header) at its repo root, so stage a clean tree and push that.
#   usage: deploy/space/push.sh https://huggingface.co/spaces/<user>/<space>
set -euo pipefail

SPACE_URL="${1:?usage: push.sh <space git url>}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp "$ROOT/deploy/space/Dockerfile" "$ROOT/deploy/space/README.md" "$STAGE/"
mkdir -p "$STAGE/deploy/space" && cp "$ROOT/deploy/space/start.sh" "$STAGE/deploy/space/"
rsync -a --exclude node_modules --exclude .next --exclude __pycache__ --exclude tests "$ROOT/services" "$ROOT/frontend" "$STAGE/"

cd "$STAGE"
git init -q -b main && git add -A && git commit -qm "Deploy"
git push --force "$SPACE_URL" main

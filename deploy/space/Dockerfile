# Single-container build for a Hugging Face Docker Space: the frontend plus the ingestion, search
# and generation services in one image. Only the frontend (port 7860) is reachable from outside;
# the three Python services listen on 127.0.0.1 and talk to each other over localhost.

# ---- stage 1: build the Next.js frontend
FROM node:20-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- stage 2: runtime (Python + the node binary)
FROM python:3.11-slim

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
COPY --from=frontend /usr/local/bin/node /usr/local/bin/node

WORKDIR /srv

# CPU-only torch: the default PyPI wheel drags in ~2 GB of CUDA libraries we can't use on a CPU Space
COPY services/ingestion/requirements.txt ingestion.txt
COPY services/search/requirements.txt search.txt
COPY services/generation/requirements.txt generation.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r ingestion.txt -r search.txt -r generation.txt

COPY services/ /srv/services/
COPY --from=frontend /build/.next /srv/frontend/.next
COPY --from=frontend /build/node_modules /srv/frontend/node_modules
COPY --from=frontend /build/package.json /srv/frontend/package.json
COPY deploy/space/start.sh /srv/start.sh

# Writable data dirs. Without persistent storage these reset on every restart (the index simply
# rebuilds and the daily quota counter resets); with persistent storage enabled, Spaces mounts
# /data over this and both survive.
RUN mkdir -p /data/index /data/cache /data/quota /data/hf && chown -R user:user /data /srv \
    && chmod +x /srv/start.sh

USER user

ENV HF_HOME=/data/hf \
    INDEX_DATA_DIR=/data/index \
    GITHUB_CACHE_DIR=/data/cache \
    QUOTA_FILE=/data/quota/quota.json \
    INGESTION_SERVICE_URL=http://127.0.0.1:8001 \
    SEARCH_SERVICE_URL=http://127.0.0.1:8002 \
    GENERATION_SERVICE_URL=http://127.0.0.1:8003 \
    PORT=7860

# Fetch the models at build time so a cold start doesn't wait on the downloads
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-mpnet-base-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 7860
CMD ["/srv/start.sh"]

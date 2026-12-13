# Portfolio RAG

A retrieval-augmented chat app that answers questions about a developer portfolio, split into four containers:

| Service | Role |
|---|---|
| `ingestion` | Pulls READMEs and CV/report PDFs from GitHub, chunks them (heading/sentence-aware), embeds and builds the FAISS/TF-IDF/BM25 index; scrapes the site header |
| `search` | Hybrid dense + sparse retrieval, query expansion or LLM rewrite, cross-encoder reranking |
| `generation` | Gemini answer generation (`/generate`), query rewriting (`/rewrite-query`), daily quota tracking |
| `frontend` | Next.js chat UI that orchestrates the three services |

## Running

```
cp .env.example .env   # fill in GEMINI_API_KEY, GITHUB_TOKEN
docker compose up --build
```

Open http://localhost:3000. The index builds on first start (`REBUILD_ON_STARTUP=true`); search picks it up when ready.

`legacy/` holds the original single-file Streamlit version for reference.

## Code layout

Each service is a thin FastAPI adapter (`main.py`, the composition root) over small classes:

- **generation:** `GenerationService` (quota gating, prompting), `GeminiClient` (`LanguageModel`), `PromptBuilder`, `QuotaTracker`
- **ingestion:** `Settings`, `GitHubClient`, `ManifestBuilder` + `SourceCollector`s, `CorpusHasher`, `ChunkLoader` + `DocumentLoader`s, `StructuredChunker`/`WordChunker`, `ExtractorRegistry`, `SparseIndexBuilder`/`DenseIndexBuilder`, `IndexStore`, `RebuildService`, `HeaderScraper`
- **search:** `Settings`, `IndexLoader`, `IndexManager`, `HybridRetriever` (+ `Scorer`s, `QueryExpander`), `CrossEncoderProvider`, `RewriteClient`, `SearchService`

`services/*/app/text_norm.py` must stay a module-level function at the same import path in ingestion and search: the pickled TF-IDF vectorizers reference it by qualified name.

## Tests

```
for s in generation ingestion search; do (cd services/$s && python -m pytest tests); done
```

## Free hosting: one VM (Oracle Always Free) or your own machine

The whole stack runs from `docker-compose.yml`; `docker-compose.prod.yml` adds restart policies, closes the frontend's host port and offers two ways in:

- **Oracle Cloud Always Free VM** (ARM, up to 24 GB RAM; x86 also works): create a VM with Ubuntu, open ports 80/443 in its security list, then `git clone`, `bash deploy/vps/setup.sh`, fill `.env` (`GEMINI_API_KEY`, `GITHUB_TOKEN`, `SITE_ADDRESS` = a free DuckDNS name pointing at the VM) and run
  `docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile https up -d --build` (Caddy provides HTTPS).
- **Your own machine + Cloudflare Tunnel** (no open ports): create a tunnel in Cloudflare Zero Trust pointing at `http://frontend:3000`, put its token in `.env` as `TUNNEL_TOKEN`, and run the same command with `--profile tunnel`. The site is only up while the machine is.

The index and quota counter live in Docker volumes, so they survive restarts.

## Alternative: Vercel (frontend) + Hugging Face Gradio Space (backend) - needs HF PRO

`deploy/hf-space/` runs the three services plus an authenticated gateway (`services/gateway`) on a free Gradio-SDK Space. The gateway exposes only `/search`, `/generate`, `/quota`, `/header` and `/ingest/status`, and rejects requests without the `X-API-Key` header.

1. Publish the backend: `deploy/hf-space/push.sh https://huggingface.co/spaces/<user>/<space>`
2. In the Space settings add secrets `GEMINI_API_KEY`, `GITHUB_TOKEN`, `GATEWAY_API_KEY` (any long random string) and the variables from `.env.example`.
3. Deploy `frontend/` to Vercel (root directory `frontend`) with env vars `BACKEND_URL=https://<user>-<space>.hf.space` and `BACKEND_API_KEY=<the same GATEWAY_API_KEY>`.

Free-tier caveats: no persistent disk (the index rebuilds and the daily quota counter resets on each restart), and the Space sleeps after ~48h idle.

## Deploying to a Hugging Face Space (Docker SDK, paid)

`deploy/space/` packages the frontend and all three services into one Docker Space (only the frontend is public; the services talk over localhost).

1. Create a Space with SDK **Docker** (CPU basic is enough).
2. In the Space's *Settings → Variables and secrets* add secrets `GEMINI_API_KEY` and `GITHUB_TOKEN`, plus the variables from `.env.example` (`GITHUB_REPOS`, `PORTFOLIO_WEBSITE_REPO`, ...).
3. Publish: `deploy/space/push.sh https://huggingface.co/spaces/<user>/<space>` (use an HF write token as the git password).
4. Optional: enable persistent storage so the index and daily-quota counter survive restarts. Without it they reset on every restart and the index rebuilds (a few minutes). Free Spaces also sleep after ~48h idle.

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

## Deploying to a Hugging Face Space

`deploy/space/` packages the frontend and all three services into one Docker Space (only the frontend is public; the services talk over localhost).

1. Create a Space with SDK **Docker** (CPU basic is enough).
2. In the Space's *Settings → Variables and secrets* add secrets `GEMINI_API_KEY` and `GITHUB_TOKEN`, plus the variables from `.env.example` (`GITHUB_REPOS`, `PORTFOLIO_WEBSITE_REPO`, ...).
3. Publish: `deploy/space/push.sh https://huggingface.co/spaces/<user>/<space>` (use an HF write token as the git password).
4. Optional: enable persistent storage so the index and daily-quota counter survive restarts. Without it they reset on every restart and the index rebuilds (a few minutes). Free Spaces also sleep after ~48h idle.

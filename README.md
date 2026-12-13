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

# ------------------------------------------------------------------------------------------------------
# Script Name: main.py
# Description: FastAPI adapter for the ingestion service. Composition root: wires the object
# graph once; all behaviour lives in the classes it wires together.
# ------------------------------------------------------------------------------------------------------

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .config import Settings
from .github_client import GitHubClient
from .header_fetch import HeaderScraper
from .index_builder import DenseIndexBuilder, IndexStore, SparseIndexBuilder
from .loader import ChunkLoader
from .manifest import CorpusHasher, ManifestBuilder
from .rebuild import RebuildService, SearchNotifier


class Container:
    """Builds and owns the service's collaborators."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.github = GitHubClient(settings)
        self.header = HeaderScraper(self.github, settings)
        self.store = IndexStore(settings)
        self.rebuilds = RebuildService(
            manifests=ManifestBuilder.default(self.github, settings),
            hasher=CorpusHasher(settings),
            loader=ChunkLoader.default(self.github, settings, self.header),
            sparse=SparseIndexBuilder(),
            dense=DenseIndexBuilder(settings),
            store=self.store,
            notifier=SearchNotifier(settings.search_service_url),
        )


container = Container(Settings.from_env())


@asynccontextmanager
async def lifespan(app: FastAPI):
    container.rebuilds.adopt_published_index()

    if container.settings.rebuild_on_startup:
        # Background, not inline: the first build downloads the embedding model and embeds the
        # whole corpus; blocking startup would fail the compose healthcheck.
        container.rebuilds.rebuild_in_background(force=False)

    yield


app = FastAPI(title="ingestion-service", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/chunks")
def get_chunks(source: str | None = None, limit: int = 50, offset: int = 0):
    """Chunks from the live index. `source` filters on source_id (substring, case-insensitive)."""
    limit = max(1, min(limit, 500))
    offset = max(0, offset)

    chunks = container.store.read_chunks()
    if not chunks:
        raise HTTPException(status_code=503, detail="no index has been published yet; POST /ingest/rebuild first")

    if source:
        needle = source.lower()
        chunks = [c for c in chunks if needle in (c.get("source_id") or "").lower()]

    return {
        "index_id": (container.store.read_pointer() or {}).get("index_id"),
        "total": len(chunks),
        "limit": limit,
        "offset": offset,
        "chunks": chunks[offset:offset + limit],
    }


@app.get("/sources")
def get_sources():
    return container.rebuilds.sources_view()


@app.post("/ingest/rebuild")
def rebuild(force: bool = False, wait: bool = False):
    """Rebuild if upstream changed (or always, with force=true). Background + 202 by default;
    wait=true blocks until done.
    """
    rebuilds = container.rebuilds

    if wait:
        result = rebuilds.rebuild(force=force)
        if result["outcome"] == "busy":
            raise HTTPException(status_code=409, detail=result["detail"])
        if result["outcome"] == "failed":
            raise HTTPException(status_code=500, detail=result)
        return result

    if rebuilds.is_building:
        raise HTTPException(status_code=409, detail="a rebuild is already in progress")

    rebuilds.rebuild_in_background(force=force)
    return {"outcome": "accepted", "detail": "rebuild started; poll GET /ingest/status"}


@app.get("/ingest/status")
def ingest_status():
    return container.rebuilds.status()


@app.get("/header")
def get_header():
    """Hero data scraped from the portfolio site; serves a stale copy if a refresh fails."""
    try:
        return container.header.fetch().as_dict()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"header fetch failed: {e}")


@app.post("/header/refresh")
def refresh_header():
    try:
        return container.header.fetch(force=True).as_dict()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"header refresh failed: {e}")

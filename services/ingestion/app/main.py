# ------------------------------------------------------------------------------------------------------
# Script Name: main.py
# Description: FastAPI application for the ingestion service. Owns the index: resolves upstream
# sources, chunks them, builds the sparse + dense indexes, publishes them to the shared volume
# and tells the search service to reload.
# ------------------------------------------------------------------------------------------------------
# Configuration

import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, HTTPException

from .config import REBUILD_ON_STARTUP, SEARCH_SERVICE_URL
from .github_docs import load_chunks_from_manifest
from .hashing import collect_source_manifest, compute_corpus_hash
from .header_fetch import fetch_portfolio_header
from .index_builder import (
    build_dense_index,
    build_sparse_index,
    make_index_id,
    persist_index,
    read_current_chunks,
    read_current_pointer,
)

# ------------------------------------------------------------------------------------------------------
# Rebuild state
#
# _rebuild_lock enforces one rebuild at a time: a build holds a SentenceTransformer and the
# full embedding matrix in memory, so concurrent builds risk exhausting the container. It is
# acquired non-blocking, and a caller that cannot get it is told the service is busy.

_rebuild_lock = threading.Lock()
_status_lock = threading.Lock()

_status: dict = {
    "state": "idle",            # idle | building | error
    "index_id": None,
    "corpus_hash": None,
    "built_at": None,
    "chunk_count": None,
    "last_rebuild_started_at": None,
    "last_rebuild_finished_at": None,
    "last_rebuild_outcome": None,   # built | skipped_unchanged | failed
    "last_error": None,
    "source_errors": [],
    "parse_errors": [],
}


def _set_status(**updates) -> None:
    with _status_lock:
        _status.update(updates)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _adopt_published_index() -> None:
    """Reflect whatever index is already on the volume into the status, so a restarted
    service reports the live index rather than looking like it has never built.
    """
    pointer = read_current_pointer()

    if pointer:
        _set_status(
            index_id=pointer.get("index_id"),
            corpus_hash=pointer.get("corpus_hash"),
            built_at=pointer.get("built_at"),
            chunk_count=pointer.get("chunk_count"),
        )

# ------------------------------------------------------------------------------------------------------
# Search notification

def _notify_search() -> bool:
    """Best-effort push so a new index goes live immediately instead of waiting for the
    search service's own poll of current.json. Failure is not an error: search polls, and
    on a cold start it may legitimately not be up yet.
    """
    try:
        response = httpx.post(f"{SEARCH_SERVICE_URL}/search/reload", timeout=30.0)
        response.raise_for_status()
        return True
    except Exception as e:
        print(f"INFO: could not notify search service to reload ({e}); it will pick the index up by polling")
        return False

# ------------------------------------------------------------------------------------------------------
# Rebuild

def run_rebuild(force: bool = False) -> dict:
    """Resolve sources -> hash -> (maybe) chunk, build, persist, notify.

    Returns a result dict describing what happened. Safe to call from a background thread;
    returns a `busy` result rather than queueing if a rebuild is already in flight.
    """
    if not _rebuild_lock.acquire(blocking=False):
        return {"outcome": "busy", "detail": "a rebuild is already in progress"}

    try:
        _set_status(state="building", last_rebuild_started_at=_now(), last_error=None)

        manifest = collect_source_manifest()
        corpus_hash = compute_corpus_hash(manifest)

        _set_status(source_errors=manifest.errors)

        pointer = read_current_pointer()

        # Skip when nothing upstream changed. Guard on the artifacts actually existing:
        # a matching hash is meaningless if the index directory was wiped.
        if not force and pointer and pointer.get("corpus_hash") == corpus_hash and read_current_chunks():
            _set_status(
                state="idle",
                last_rebuild_finished_at=_now(),
                last_rebuild_outcome="skipped_unchanged",
            )
            return {
                "outcome": "skipped_unchanged",
                "index_id": pointer.get("index_id"),
                "corpus_hash": corpus_hash,
                "chunk_count": pointer.get("chunk_count"),
            }

        chunks, parse_errors = load_chunks_from_manifest(manifest)
        _set_status(parse_errors=parse_errors)

        if not chunks:
            # Publishing an empty index would take a working search service down, so refuse.
            message = "no chunks produced from any source; keeping the existing index"
            _set_status(
                state="error",
                last_error=message,
                last_rebuild_finished_at=_now(),
                last_rebuild_outcome="failed",
            )
            return {
                "outcome": "failed",
                "detail": message,
                "source_errors": manifest.errors,
                "parse_errors": parse_errors,
            }

        sparse = build_sparse_index(chunks)
        dense = build_dense_index(chunks)

        index_id = make_index_id(corpus_hash)
        meta = persist_index(index_id, chunks, sparse, dense, corpus_hash=corpus_hash)

        notified = _notify_search()

        _set_status(
            state="idle",
            index_id=index_id,
            corpus_hash=corpus_hash,
            built_at=meta["built_at"],
            chunk_count=meta["chunk_count"],
            last_rebuild_finished_at=_now(),
            last_rebuild_outcome="built",
        )

        return {
            "outcome": "built",
            "index_id": index_id,
            "corpus_hash": corpus_hash,
            "chunk_count": meta["chunk_count"],
            "embedding_dim": meta["embedding_dim"],
            "search_notified": notified,
            "source_errors": manifest.errors,
            "parse_errors": parse_errors,
        }

    except Exception as e:
        _set_status(
            state="error",
            last_error=f"{type(e).__name__}: {e}",
            last_rebuild_finished_at=_now(),
            last_rebuild_outcome="failed",
        )
        return {"outcome": "failed", "detail": f"{type(e).__name__}: {e}"}

    finally:
        _rebuild_lock.release()


def _rebuild_in_background(force: bool = False) -> None:
    threading.Thread(target=run_rebuild, kwargs={"force": force}, daemon=True).start()

# ------------------------------------------------------------------------------------------------------
# App

@asynccontextmanager
async def lifespan(app: FastAPI):
    _adopt_published_index()

    if REBUILD_ON_STARTUP:
        # Background, not inline: the first build downloads the embedding model and embeds
        # the whole corpus. Blocking startup on that would fail the compose healthcheck and
        # keep the search service from ever starting.
        _rebuild_in_background(force=False)

    yield


app = FastAPI(title="ingestion-service", lifespan=lifespan)

# ------------------------------------------------------------------------------------------------------
# Endpoints

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/chunks")
def get_chunks(source: str | None = None, limit: int = 50, offset: int = 0):
    """Chunks from the live index. `source` filters on source_id (substring, case-insensitive)."""
    limit = max(1, min(limit, 500))
    offset = max(0, offset)

    chunks = read_current_chunks()

    if not chunks:
        raise HTTPException(status_code=503, detail="no index has been published yet; POST /ingest/rebuild first")

    if source:
        needle = source.lower()
        chunks = [c for c in chunks if needle in (c.get("source_id") or "").lower()]

    pointer = read_current_pointer() or {}

    return {
        "index_id": pointer.get("index_id"),
        "total": len(chunks),
        "limit": limit,
        "offset": offset,
        "chunks": chunks[offset:offset + limit],
    }


@app.get("/sources")
def get_sources():
    """Every upstream source we would ingest, with its resolved blob sha and fetch status,
    alongside which of them the live index was actually built from.
    """
    manifest = collect_source_manifest()
    pointer = read_current_pointer() or {}

    indexed_source_ids = {c.get("source_id") for c in read_current_chunks()}

    return {
        "index_id": pointer.get("index_id"),
        "corpus_hash": compute_corpus_hash(manifest),
        "indexed_corpus_hash": pointer.get("corpus_hash"),
        "stale": bool(pointer) and pointer.get("corpus_hash") != compute_corpus_hash(manifest),
        "errors": manifest.errors,
        "sources": [
            {**source.as_dict(), "in_current_index": source.source_id in indexed_source_ids}
            for source in manifest.sources
        ],
    }


@app.post("/ingest/rebuild")
def rebuild(force: bool = False, wait: bool = False):
    """Rebuild the index if upstream content changed (or always, with force=true).

    Runs in the background and returns 202 by default; pass wait=true to block until the
    build finishes, which is the useful mode from a terminal.
    """
    if wait:
        result = run_rebuild(force=force)

        if result["outcome"] == "busy":
            raise HTTPException(status_code=409, detail=result["detail"])

        if result["outcome"] == "failed":
            raise HTTPException(status_code=500, detail=result)

        return result

    if _rebuild_lock.locked():
        raise HTTPException(status_code=409, detail="a rebuild is already in progress")

    _rebuild_in_background(force=force)

    return {"outcome": "accepted", "detail": "rebuild started; poll GET /ingest/status"}


@app.get("/ingest/status")
def ingest_status():
    with _status_lock:
        snapshot = dict(_status)

    pointer = read_current_pointer()

    return {
        **snapshot,
        "building": _rebuild_lock.locked(),
        "has_index": pointer is not None,
        "current": pointer,
    }


@app.get("/header")
def get_header():
    """Name/role/photo/CTAs/stats scraped from the portfolio website's hero section.
    Cached for GITHUB_CACHE_TTL_SECONDS; serves a stale copy (stale=true) rather than
    erroring if a refresh attempt fails but a previous successful scrape exists.
    """
    try:
        result = fetch_portfolio_header()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"header fetch failed: {e}")

    return result.as_dict()


@app.post("/header/refresh")
def refresh_header():
    """Re-scrape the header, bypassing the TTL cache."""
    try:
        result = fetch_portfolio_header(force=True)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"header refresh failed: {e}")

    return result.as_dict()

# ------------------------------------------------------------------------------------------------------
# Script Name: main.py
# Description: FastAPI application for the search service. Holds the currently loaded index in
# memory, serves hybrid retrieval over it, and keeps itself in sync with ingestion's publishes
# via a best-effort push (POST /search/reload) backed by a polling fallback.
# ------------------------------------------------------------------------------------------------------
# Configuration

import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

from . import retrieval
from .config import (
    INDEX_DATA_DIR,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    POLL_INTERVAL_LOADED_SECONDS,
    POLL_INTERVAL_UNLOADED_SECONDS,
    SYNONYM_MAP,
)
from .cross_encoder import get_cross_encoder
from .index_loader import IndexNotReadyError, LoadedIndex, load_current_index, poll_for_new_index
from .rewrite_client import rewrite_query

# ------------------------------------------------------------------------------------------------------
# State
#
# _state["loaded_index"] is swapped wholesale on reload, never mutated in place, so a request
# that grabbed a reference before a swap keeps querying a complete, consistent index for its
# whole lifetime even if a newer one lands mid-request.

_lock = threading.RLock()
_stop_event = threading.Event()

_state: dict = {
    "loaded_index": None,       # LoadedIndex | None
    "load_error": None,         # str | None - last load attempt's failure, for /healthz visibility
    "last_checked_at": None,
}


def _current_index() -> LoadedIndex | None:
    with _lock:
        return _state["loaded_index"]


def _attempt_reload(force: bool = False) -> bool:
    """Try to (re)load the published index. Returns True if the in-memory index changed."""
    current_id = _state["loaded_index"].index_id if _state["loaded_index"] else None

    if not force and not poll_for_new_index(current_id, INDEX_DATA_DIR):
        with _lock:
            _state["last_checked_at"] = datetime.now(timezone.utc).isoformat()
        return False

    try:
        loaded = load_current_index(INDEX_DATA_DIR)
    except IndexNotReadyError as e:
        with _lock:
            _state["load_error"] = str(e)
            _state["last_checked_at"] = datetime.now(timezone.utc).isoformat()
        return False
    except Exception as e:
        # a corrupt/partial artifact set, an unexpected joblib error, etc. - log and keep
        # serving whatever index (if any) is already loaded rather than crashing the service
        print(f"WARNING: index reload failed: {type(e).__name__}: {e}")
        with _lock:
            _state["load_error"] = f"{type(e).__name__}: {e}"
            _state["last_checked_at"] = datetime.now(timezone.utc).isoformat()
        return False

    with _lock:
        changed = _state["loaded_index"] is None or _state["loaded_index"].index_id != loaded.index_id
        _state["loaded_index"] = loaded
        _state["load_error"] = None
        _state["last_checked_at"] = datetime.now(timezone.utc).isoformat()

    if changed:
        print(f"INFO: search service now serving index {loaded.index_id} ({len(loaded.chunks)} chunks)")

    return changed


def _poll_loop() -> None:
    while not _stop_event.is_set():
        interval = POLL_INTERVAL_LOADED_SECONDS if _current_index() else POLL_INTERVAL_UNLOADED_SECONDS
        _stop_event.wait(interval)

        if _stop_event.is_set():
            break

        _attempt_reload(force=False)

# ------------------------------------------------------------------------------------------------------
# App

@asynccontextmanager
async def lifespan(app: FastAPI):
    # One synchronous attempt at startup so a container that comes up after ingestion has
    # already published is immediately useful, rather than waiting a full poll interval.
    _attempt_reload(force=True)

    # Warm the cross-encoder eagerly too: loading it lazily on the first query would make
    # that request pay the model-load latency.
    try:
        get_cross_encoder()
    except Exception as e:
        print(f"WARNING: cross-encoder failed to preload, will retry on first query: {e}")

    poll_thread = threading.Thread(target=_poll_loop, daemon=True)
    poll_thread.start()

    yield

    _stop_event.set()


app = FastAPI(title="search-service", lifespan=lifespan)

# ------------------------------------------------------------------------------------------------------
# Endpoints

@app.get("/healthz")
def healthz():
    loaded = _current_index()

    return {
        "status": "ok" if loaded else "degraded",
        "index_id": loaded.index_id if loaded else None,
        "loaded": loaded is not None,
        "chunk_count": len(loaded.chunks) if loaded else 0,
        "load_error": _state["load_error"],
        "last_checked_at": _state["last_checked_at"],
    }


@app.post("/search")
def search(payload: dict):
    loaded = _current_index()

    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "index_not_ready",
                "detail": _state["load_error"] or "no index has been published yet",
            },
        )

    query = (payload.get("query") or "").strip()

    if not query:
        raise HTTPException(status_code=422, detail={"error": "query is required"})

    top_k = payload.get("top_k") or DEFAULT_TOP_K
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail={"error": "top_k must be an integer"})
    top_k = max(1, min(top_k, MAX_TOP_K))

    rewritten_query, was_rewritten = (None, False)
    if payload.get("rewrite_query"):
        prf_titles = retrieval.get_prf_titles(query, loaded)
        rewritten_query, was_rewritten = rewrite_query(query, prf_titles)

    try:
        results = retrieval.retrieve(
            query=query,
            loaded_index=loaded,
            cross_encoder=get_cross_encoder(),
            top_k=top_k,
            rewritten_query=rewritten_query if was_rewritten else None,
            synonym_map=SYNONYM_MAP,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": "retrieval_failed", "detail": str(e)})

    return {
        "index_id": loaded.index_id,
        "query": query,
        "query_used": rewritten_query if was_rewritten else query,
        "rewritten": was_rewritten,
        "results": [
            {
                "index": i + 1,
                "chunk_id": r["chunk"]["chunk_id"],
                "source_type": r["chunk"]["source_type"],
                "source_id": r["chunk"]["source_id"],
                "title": r["chunk"]["title"],
                "text": r["chunk"]["text"],
                "href": r["chunk"].get("href"),
                "score": r["score"],
                "fused_score": r["fused_score"],
            }
            for i, r in enumerate(results)
        ],
    }


@app.post("/search/reload")
def reload_index():
    """Called by ingestion right after a publish (best-effort push), and safe to call
    manually. Forces a reload regardless of what poll_for_new_index would say.
    """
    changed = _attempt_reload(force=True)
    loaded = _current_index()

    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail={"error": "index_not_ready", "detail": _state["load_error"]},
        )

    return {"reloaded": changed, "index_id": loaded.index_id, "chunk_count": len(loaded.chunks)}

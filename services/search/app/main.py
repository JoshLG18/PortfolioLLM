# ------------------------------------------------------------------------------------------------------
# Script Name: main.py
# Description: FastAPI adapter for the search service. Composition root wires the object graph;
# behaviour lives in IndexManager, HybridRetriever and SearchService.
# ------------------------------------------------------------------------------------------------------

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .config import Settings
from .cross_encoder import CrossEncoderProvider
from .index_loader import IndexLoader
from .index_manager import IndexManager
from .retrieval import HybridRetriever
from .rewrite_client import RewriteClient
from .service import IndexNotLoaded, InvalidRequest, SearchService

settings = Settings.from_env()
cross_encoder = CrossEncoderProvider()
indexes = IndexManager(IndexLoader(settings.index_data_dir), settings)
service = SearchService(
    indexes, HybridRetriever(settings, cross_encoder), RewriteClient(settings.generation_service_url), settings
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One synchronous attempt so a container that starts after ingestion published is useful at once.
    indexes.reload(force=True)

    # Warm the cross-encoder so the first query doesn't pay the model-load latency.
    try:
        cross_encoder.get()
    except Exception as e:
        print(f"WARNING: cross-encoder failed to preload, will retry on first query: {e}")

    indexes.start_polling()
    yield
    indexes.stop()


app = FastAPI(title="search-service", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return indexes.health()


@app.post("/search")
def search(payload: dict):
    try:
        return service.search(payload)
    except IndexNotLoaded as e:
        raise HTTPException(status_code=503, detail={"error": "index_not_ready", "detail": e.detail})
    except InvalidRequest as e:
        raise HTTPException(status_code=422, detail={"error": str(e)})
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": "retrieval_failed", "detail": str(e)})


@app.post("/search/reload")
def reload_index():
    """Called by ingestion right after a publish (best-effort push); forces a reload."""
    changed = indexes.reload(force=True)
    loaded = indexes.current

    if loaded is None:
        raise HTTPException(status_code=503, detail={"error": "index_not_ready", "detail": indexes.load_error})

    return {"reloaded": changed, "index_id": loaded.index_id, "chunk_count": len(loaded)}

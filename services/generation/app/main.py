# ------------------------------------------------------------------------------------------------------
# Script Name: main.py
# Description: FastAPI adapter for the generation service. All logic lives in GenerationService.
# ------------------------------------------------------------------------------------------------------

from fastapi import FastAPI, HTTPException

from .gemini_client import GeminiClient
from .quota import QuotaTracker
from .service import GenerationService, QuotaExceeded

service = GenerationService(model=GeminiClient(), quota=QuotaTracker.from_env())

app = FastAPI(title="generation-service")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate")
def generate(payload: dict):
    try:
        return service.answer(payload["question"], payload["sources"], payload.get("temperature", 0.3))
    except QuotaExceeded:
        raise HTTPException(
            status_code=429,
            detail={"error": "quota_exceeded", "remaining": 0, "limit": service.quota.daily_limit},
        )


@app.post("/rewrite-query")
def rewrite_query(payload: dict):
    query = (payload.get("query") or "").strip()
    if not query:
        raise HTTPException(status_code=422, detail={"error": "query is required"})

    return {"rewritten_query": service.rewrite_query(query, payload.get("pseudo_relevance_titles") or [])}


@app.get("/quota")
def quota():
    return service.quota_info()

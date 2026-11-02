# ------------------------------------------------------------------------------------------------------
# Script Name: rewrite_client.py
# Description: Optional LLM-based query rewrite, delegated to the generation service so the
# search service never needs its own Gemini credentials. Falls back to the original query
# whenever generation is unreachable OR hasn't implemented the endpoint yet (currently always -
# POST /rewrite-query is still a TODO on the generation side) so callers get the same shape of
# result either way and don't need to special-case "not implemented yet".
# ------------------------------------------------------------------------------------------------------

import httpx

from .config import GENERATION_SERVICE_URL

REWRITE_TIMEOUT_SECONDS = 10.0


def rewrite_query(query: str, pseudo_relevance_titles: list[str]) -> tuple[str, bool]:
    """Returns (query_to_use, was_rewritten). was_rewritten is False whenever the fallback
    path was taken, so callers (retrieval.retrieve) know to apply static expand_query instead.
    """
    try:
        response = httpx.post(
            f"{GENERATION_SERVICE_URL}/rewrite-query",
            json={"query": query, "pseudo_relevance_titles": pseudo_relevance_titles},
            timeout=REWRITE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

        rewritten = (response.json() or {}).get("rewritten_query", "").strip()

        if rewritten:
            return rewritten, True

    except Exception as e:
        print(f"INFO: query rewrite unavailable ({e}); falling back to static expansion")

    return query, False

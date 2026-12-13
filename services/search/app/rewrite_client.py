# ------------------------------------------------------------------------------------------------------
# Script Name: rewrite_client.py
# Description: Optional LLM-based query rewrite, delegated to the generation service so the search
# service never needs Gemini credentials. Falls back to the original query whenever generation is
# unreachable, errors, or returns nothing.
# ------------------------------------------------------------------------------------------------------

import httpx


class RewriteClient:
    TIMEOUT_SECONDS = 10.0

    def __init__(self, generation_service_url: str):
        self.base_url = generation_service_url

    def rewrite(self, query: str, pseudo_relevance_titles: list[str]) -> tuple[str, bool]:
        """Returns (query_to_use, was_rewritten). was_rewritten is False on any fallback path,
        so callers know to apply static expansion instead.
        """
        try:
            response = httpx.post(
                f"{self.base_url}/rewrite-query",
                json={"query": query, "pseudo_relevance_titles": pseudo_relevance_titles},
                timeout=self.TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            rewritten = ((response.json() or {}).get("rewritten_query") or "").strip()
            if rewritten:
                return rewritten, True
        except Exception as e:
            print(f"INFO: query rewrite unavailable ({e}); falling back to static expansion")

        return query, False

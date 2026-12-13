# ------------------------------------------------------------------------------------------------------
# Script Name: service.py
# Description: SearchService turns a raw search request into results, independent of HTTP.
# ------------------------------------------------------------------------------------------------------

from .config import Settings
from .index_manager import IndexManager
from .retrieval import HybridRetriever
from .rewrite_client import RewriteClient


class IndexNotLoaded(Exception):
    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class InvalidRequest(ValueError):
    pass


class SearchService:
    def __init__(self, indexes: IndexManager, retriever: HybridRetriever, rewriter: RewriteClient, settings: Settings):
        self.indexes, self.retriever, self.rewriter, self.settings = indexes, retriever, rewriter, settings

    def _top_k(self, raw) -> int:
        try:
            top_k = int(raw or self.settings.default_top_k)
        except (TypeError, ValueError):
            raise InvalidRequest("top_k must be an integer")
        return max(1, min(top_k, self.settings.max_top_k))

    def search(self, payload: dict) -> dict:
        index = self.indexes.current
        if index is None:
            raise IndexNotLoaded(self.indexes.load_error or "no index has been published yet")

        query = (payload.get("query") or "").strip()
        if not query:
            raise InvalidRequest("query is required")
        top_k = self._top_k(payload.get("top_k"))

        rewritten, was_rewritten = None, False
        if payload.get("rewrite_query"):
            titles = self.retriever.expander.prf_titles(query, index)
            rewritten, was_rewritten = self.rewriter.rewrite(query, titles)

        results = self.retriever.retrieve(query, index, top_k, rewritten if was_rewritten else None)

        return {
            "index_id": index.index_id,
            "query": query,
            "query_used": rewritten if was_rewritten else query,
            "rewritten": was_rewritten,
            "results": [
                {
                    "index": i + 1,
                    "chunk_id": r.chunk["chunk_id"],
                    "source_type": r.chunk["source_type"],
                    "source_id": r.chunk["source_id"],
                    "title": r.chunk["title"],
                    "text": r.chunk["text"],
                    "href": r.chunk.get("href"),
                    "score": r.score,
                    "fused_score": r.fused_score,
                }
                for i, r in enumerate(results)
            ],
        }

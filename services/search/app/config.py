# ------------------------------------------------------------------------------------------------------
# Script Name: config.py
# Description: Immutable Settings object for the search service, built from environment variables.
# docker-compose forwards unset variables as the EMPTY STRING, so empty is treated as absent.
# ------------------------------------------------------------------------------------------------------

import os
from dataclasses import dataclass, field


class Env:
    def __init__(self, environ: dict[str, str] | None = None):
        self._environ = os.environ if environ is None else environ

    def str(self, name: str, default: str) -> str:
        return self._environ.get(name, "").strip() or default

    def float(self, name: str, default: float) -> float:
        try:
            return float(self.str(name, str(default)))
        except ValueError:
            return default

    def int(self, name: str, default: int) -> int:
        try:
            return int(self.str(name, str(default)))
        except ValueError:
            return default


DEFAULT_SYNONYMS: dict[str, list[str]] = {
    "cv": ["resume", "résumé"],
    "llm": ["language model", "genai", "foundation model"],
    "genai": ["generative ai", "foundation model"],
    "streamlit": ["python web app", "web app"],
    "nlp": ["natural language processing"],
    "retrieval": ["rag", "document search"],
    "rag": ["retrieval augmented generation", "retrieval"],
    "internship": ["placement"],
    "dissertation": ["the intersection of machine learning and type 1 diabetes"],
}


@dataclass(frozen=True)
class Settings:
    index_data_dir: str = "/data/index"
    generation_service_url: str = "http://generation:8000"

    # Poll fast while no index has loaded (first boot races ingestion's first build), slowly once
    # live - ingestion's POST /search/reload makes steady-state polling only a fallback.
    poll_interval_unloaded_seconds: float = 5.0
    poll_interval_loaded_seconds: float = 30.0

    # Retrieval: fusion weights and candidate counts
    w_dense: float = 0.50
    w_sparse: float = 0.30
    w_bm25: float = 0.20
    dense_candidates: int = 64
    final_pool: int = 32
    default_top_k: int = 6
    max_top_k: int = 20
    dedup_cos_thresh: float = 0.90

    # Characters of chunk text handed to the cross-encoder per candidate
    rerank_char_limit: int = 800

    prf_top_n: int = 10       # pseudo-relevance-feedback candidate titles
    prf_titles_used: int = 2  # how many of those get appended to the query

    synonym_map: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_SYNONYMS))

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Settings":
        e = Env(environ)
        d = cls
        return cls(
            index_data_dir=e.str("INDEX_DATA_DIR", d.index_data_dir),
            generation_service_url=e.str("GENERATION_SERVICE_URL", d.generation_service_url),
            poll_interval_unloaded_seconds=e.float("POLL_INTERVAL_UNLOADED_SECONDS", d.poll_interval_unloaded_seconds),
            poll_interval_loaded_seconds=e.float("POLL_INTERVAL_LOADED_SECONDS", d.poll_interval_loaded_seconds),
            w_dense=e.float("W_DENSE", d.w_dense),
            w_sparse=e.float("W_SPARSE", d.w_sparse),
            w_bm25=e.float("W_BM25", d.w_bm25),
            dense_candidates=e.int("DENSE_CANDIDATES", d.dense_candidates),
            final_pool=e.int("FINAL_POOL", d.final_pool),
            default_top_k=e.int("DEFAULT_TOP_K", d.default_top_k),
            max_top_k=e.int("MAX_TOP_K", d.max_top_k),
            dedup_cos_thresh=e.float("DEDUP_COS_THRESH", d.dedup_cos_thresh),
            rerank_char_limit=e.int("RERANK_CHAR_LIMIT", d.rerank_char_limit),
            prf_top_n=e.int("PRF_TOP_N", d.prf_top_n),
        )

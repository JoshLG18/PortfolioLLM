import os

# ------------------------------------------------------------------------------------------------------
# Env helpers
#
# docker-compose forwards variables as `- FOO=${FOO}`, which sets FOO to the EMPTY STRING when
# unset on the host rather than leaving it absent - mirrors services/ingestion/app/config.py.
# ------------------------------------------------------------------------------------------------------

def _env(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default

# ------------------------------------------------------------------------------------------------------
# Storage / peers

INDEX_DATA_DIR = _env("INDEX_DATA_DIR", "/data/index")
GENERATION_SERVICE_URL = _env("GENERATION_SERVICE_URL", "http://generation:8000")

# ------------------------------------------------------------------------------------------------------
# Index poll cadence
#
# Fast while no index has ever loaded (first boot is racing ingestion's first build), slow
# once an index is live - a reload is also triggered immediately on ingestion's best-effort
# POST /search/reload, so steady-state polling only matters as a fallback for a missed call.

POLL_INTERVAL_UNLOADED_SECONDS = _env_float("POLL_INTERVAL_UNLOADED_SECONDS", 5.0)
POLL_INTERVAL_LOADED_SECONDS = _env_float("POLL_INTERVAL_LOADED_SECONDS", 30.0)

# ------------------------------------------------------------------------------------------------------
# Retrieval - mirrors legacy/app.py's module-level constants (lines 409-420)

CHUNK_WORDS = 800
CHUNK_OVERLAP_WORDS = 100

W_DENSE = _env_float("W_DENSE", 0.50)
W_SPARSE = _env_float("W_SPARSE", 0.30)
W_BM25 = _env_float("W_BM25", 0.20)

DENSE_CANDIDATES = _env_int("DENSE_CANDIDATES", 64)
FINAL_POOL = _env_int("FINAL_POOL", 32)
DEFAULT_TOP_K = _env_int("DEFAULT_TOP_K", 6)
MAX_TOP_K = _env_int("MAX_TOP_K", 20)
DEDUP_COS_THRESH = _env_float("DEDUP_COS_THRESH", 0.90)

# Characters of chunk text handed to the cross-encoder per candidate (keeps the batch cheap -
# reranking only needs enough text to judge relevance, not the full chunk).
RERANK_CHAR_LIMIT = _env_int("RERANK_CHAR_LIMIT", 800)

PRF_TOP_N = _env_int("PRF_TOP_N", 10)   # pseudo-relevance-feedback candidate titles
PRF_TITLES_USED = 2                     # how many of those actually get appended to the query

SYNONYM_MAP: dict[str, list[str]] = {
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

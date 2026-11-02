# ------------------------------------------------------------------------------------------------------
# Script Name: index_loader.py
# Description: Reads the artifacts ingestion's index_builder.persist_index() wrote to the shared
# index volume. Filenames and the current.json pointer format are the contract between the two
# services - see services/ingestion/app/index_builder.py's "On-disk artifact names" block.
# ------------------------------------------------------------------------------------------------------
# Configuration

import json
import os
from dataclasses import dataclass

import faiss
import joblib
import numpy as np
from scipy.sparse import load_npz
from sentence_transformers import SentenceTransformer

CURRENT_POINTER = "current.json"

F_META = "meta.json"
F_CHUNKS = "chunks.json"
F_TFIDF_WORD = "tfidf_word.joblib"
F_TFIDF_CHAR = "tfidf_char.joblib"
F_TFIDF_TITLE = "tfidf_title.joblib"
F_SPARSE = "sparse_matrix.npz"
F_BM25 = "bm25.joblib"
F_EMBEDDINGS = "embeddings.npy"
F_FAISS = "faiss.index"

# ------------------------------------------------------------------------------------------------------
# Types

@dataclass
class LoadedIndex:
    index_id: str
    meta: dict                  # chunking_version, embed_model, title_weight, chunk_count, built_at, ...
    chunks: list                # list[dict] - Chunk fields, as persisted (no app.chunking import needed)
    tfidf_word: object
    tfidf_char: object
    tfidf_title: object
    sparse_matrix: object
    bm25: object
    embeddings: object          # np.ndarray, float32, L2-normalised
    faiss_index: object
    embedder: object            # SentenceTransformer, loaded fresh here - never persisted by ingestion

    @property
    def title_weight(self) -> float:
        return float(self.meta.get("title_weight", 2.0))

# ------------------------------------------------------------------------------------------------------
# Functions

class IndexNotReadyError(RuntimeError):
    """Raised when no index has been published yet, or the pointer/artifacts are missing/corrupt."""


def read_current_pointer(index_data_dir: str) -> dict | None:
    path = os.path.join(index_data_dir, CURRENT_POINTER)

    if not os.path.exists(path):
        return None

    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        # a reader can race a writer's os.replace() and see a transient missing/partial
        # file; treat it the same as "not published yet" rather than crashing a poll loop
        return None


def load_current_index(index_data_dir: str) -> LoadedIndex:
    """Load every artifact for the currently published index.

    Builds a fresh SentenceTransformer for query encoding - the dense index persists
    embeddings and the FAISS structure but not the model object itself (ingestion's
    index_builder deliberately avoids persisting it, since search already needs its own
    copy to encode queries).
    """
    pointer = read_current_pointer(index_data_dir)

    if pointer is None:
        raise IndexNotReadyError(
            f"no index published yet (missing {os.path.join(index_data_dir, CURRENT_POINTER)}); "
            "trigger a build with POST /ingest/rebuild on the ingestion service"
        )

    build_dir = os.path.join(index_data_dir, pointer["path"])

    try:
        with open(os.path.join(build_dir, F_META), encoding="utf-8") as f:
            meta = json.load(f)

        with open(os.path.join(build_dir, F_CHUNKS), encoding="utf-8") as f:
            chunks = json.load(f)

        tfidf_word = joblib.load(os.path.join(build_dir, F_TFIDF_WORD))
        tfidf_char = joblib.load(os.path.join(build_dir, F_TFIDF_CHAR))
        tfidf_title = joblib.load(os.path.join(build_dir, F_TFIDF_TITLE))
        sparse_matrix = load_npz(os.path.join(build_dir, F_SPARSE))
        bm25 = joblib.load(os.path.join(build_dir, F_BM25))

        embeddings = np.load(os.path.join(build_dir, F_EMBEDDINGS))
        faiss_index = faiss.read_index(os.path.join(build_dir, F_FAISS))
    except (OSError, json.JSONDecodeError) as e:
        raise IndexNotReadyError(
            f"index {pointer.get('index_id')} is published but its artifacts in {build_dir} "
            f"could not be read ({e}); it may have been pruned or a build may be in progress"
        ) from e

    embedder = SentenceTransformer(meta.get("embed_model") or pointer.get("embed_model"))

    return LoadedIndex(
        index_id=pointer["index_id"],
        meta=meta,
        chunks=chunks,
        tfidf_word=tfidf_word,
        tfidf_char=tfidf_char,
        tfidf_title=tfidf_title,
        sparse_matrix=sparse_matrix,
        bm25=bm25,
        embeddings=embeddings,
        faiss_index=faiss_index,
        embedder=embedder,
    )


def poll_for_new_index(current_index_id: str | None, index_data_dir: str) -> bool:
    """Cheap check (reads only current.json, not the full artifact set) for whether a
    different index has been published since current_index_id was loaded.
    """
    pointer = read_current_pointer(index_data_dir)

    if pointer is None:
        return False

    return pointer.get("index_id") != current_index_id

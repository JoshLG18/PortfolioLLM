# ------------------------------------------------------------------------------------------------------
# Script Name: index_loader.py
# Description: Reads the artifacts ingestion's IndexStore wrote to the shared index volume.
# Filenames and the current.json pointer format are the contract between the two services - see
# services/ingestion/app/index_builder.py (IndexStore).
# ------------------------------------------------------------------------------------------------------

import json
import os
from dataclasses import dataclass
from typing import Any


class IndexNotReadyError(RuntimeError):
    """No index published yet, or the pointer/artifacts are missing/corrupt."""


@dataclass
class LoadedIndex:
    index_id: str
    meta: dict              # chunking_version, embed_model, title_weight, chunk_count, built_at, ...
    chunks: list            # list[dict] - Chunk fields as persisted
    tfidf_word: Any
    tfidf_char: Any
    tfidf_title: Any
    sparse_matrix: Any
    bm25: Any
    embeddings: Any         # np.ndarray, float32, L2-normalised
    faiss_index: Any
    embedder: Any           # SentenceTransformer, loaded here - never persisted by ingestion

    @property
    def title_weight(self) -> float:
        return float(self.meta.get("title_weight", 2.0))

    def __len__(self) -> int:
        return len(self.chunks)


class IndexLoader:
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

    def __init__(self, index_data_dir: str):
        self.index_data_dir = index_data_dir

    def read_pointer(self) -> dict | None:
        path = os.path.join(self.index_data_dir, self.CURRENT_POINTER)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            # a reader can race a writer's os.replace(); treat as "not published yet"
            return None

    def has_new_index(self, current_index_id: str | None) -> bool:
        """Cheap check (reads only current.json) for whether a different index was published."""
        pointer = self.read_pointer()
        return pointer is not None and pointer.get("index_id") != current_index_id

    def load(self) -> LoadedIndex:
        import faiss
        import joblib
        import numpy as np
        from scipy.sparse import load_npz
        from sentence_transformers import SentenceTransformer

        pointer = self.read_pointer()
        if pointer is None:
            raise IndexNotReadyError(
                f"no index published yet (missing {os.path.join(self.index_data_dir, self.CURRENT_POINTER)}); "
                "trigger a build with POST /ingest/rebuild on the ingestion service"
            )

        build_dir = os.path.join(self.index_data_dir, pointer["path"])

        def at(name: str) -> str:
            return os.path.join(build_dir, name)

        try:
            with open(at(self.F_META), encoding="utf-8") as f:
                meta = json.load(f)
            with open(at(self.F_CHUNKS), encoding="utf-8") as f:
                chunks = json.load(f)

            artifacts = dict(
                tfidf_word=joblib.load(at(self.F_TFIDF_WORD)),
                tfidf_char=joblib.load(at(self.F_TFIDF_CHAR)),
                tfidf_title=joblib.load(at(self.F_TFIDF_TITLE)),
                sparse_matrix=load_npz(at(self.F_SPARSE)),
                bm25=joblib.load(at(self.F_BM25)),
                embeddings=np.load(at(self.F_EMBEDDINGS)),
                faiss_index=faiss.read_index(at(self.F_FAISS)),
            )
        except (OSError, json.JSONDecodeError) as e:
            raise IndexNotReadyError(
                f"index {pointer.get('index_id')} is published but its artifacts in {build_dir} "
                f"could not be read ({e}); it may have been pruned or a build may be in progress"
            ) from e

        return LoadedIndex(
            index_id=pointer["index_id"],
            meta=meta,
            chunks=chunks,
            embedder=SentenceTransformer(meta.get("embed_model") or pointer.get("embed_model")),
            **artifacts,
        )

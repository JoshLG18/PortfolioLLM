# ------------------------------------------------------------------------------------------------------
# Script Name: index_builder.py
# Description: Builds the sparse (TF-IDF x3 + BM25) and dense (sentence-transformers + FAISS)
# indexes from chunks, and IndexStore persists them to the shared volume under an immutable
# index_id, publishing by atomically swapping the current.json pointer.
# Heavy dependencies are imported lazily so the module (and its tests) load without them.
# ------------------------------------------------------------------------------------------------------

import json
import os
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from .chunking import Chunk
from .config import Settings
from .text_norm import stem_analyser

# Title TF-IDF is upweighted before being stacked with the word/char blocks. The search service
# must apply the SAME multiplier to the query side (it reads it back from meta.json).
TITLE_WEIGHT = 2.0


@dataclass
class SparseIndex:
    vec_word: Any
    vec_char: Any
    vec_title: Any
    sparse_matrix: Any
    bm25: Any


@dataclass
class DenseIndex:
    embedder: Any
    faiss_index: Any
    vectors: Any


class SparseIndexBuilder:
    def build(self, chunks: list[Chunk]) -> SparseIndex:
        from rank_bm25 import BM25Okapi
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [c.text for c in chunks]
        titles = [c.title for c in chunks]

        # min_df=2 prunes single-document terms but empties the vocabulary on a tiny corpus.
        min_df = 2 if len(corpus) >= 5 else 1

        vw = TfidfVectorizer(analyzer=stem_analyser, ngram_range=(1, 2), sublinear_tf=True,
                             min_df=min_df, max_df=0.9, norm="l2", lowercase=False)
        vc = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True,
                             min_df=min_df, max_df=0.95, norm="l2")
        vt = TfidfVectorizer(analyzer=stem_analyser, ngram_range=(1, 2), sublinear_tf=True,
                             min_df=1, max_df=0.95, norm="l2", lowercase=False)

        matrix = hstack(
            [vw.fit_transform(corpus), vc.fit_transform(corpus), vt.fit_transform(titles) * TITLE_WEIGHT],
            format="csr",
        )
        bm25 = BM25Okapi([stem_analyser(text) for text in corpus])

        return SparseIndex(vw, vc, vt, matrix, bm25)


class DenseIndexBuilder:
    def __init__(self, settings: Settings):
        self.settings = settings

    def build(self, chunks: list[Chunk]) -> DenseIndex:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(self.settings.embed_model_name)
        vectors = embedder.encode(
            [c.text for c in chunks],
            batch_size=64, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True,
        )
        vectors = np.ascontiguousarray(vectors, dtype="float32")  # FAISS requires float32

        # vectors are L2-normalised, so inner product == cosine similarity
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        return DenseIndex(embedder, index, vectors)


class IndexStore:
    """Reads and writes published indexes on the shared volume. The filenames below and the
    current.json pointer format are the contract with the search service's index loader.
    """

    CURRENT_POINTER = "current.json"
    BY_ID_DIR = "by-id"

    F_META = "meta.json"
    F_CHUNKS = "chunks.json"
    F_TFIDF_WORD = "tfidf_word.joblib"
    F_TFIDF_CHAR = "tfidf_char.joblib"
    F_TFIDF_TITLE = "tfidf_title.joblib"
    F_SPARSE = "sparse_matrix.npz"
    F_BM25 = "bm25.joblib"
    F_EMBEDDINGS = "embeddings.npy"
    F_FAISS = "faiss.index"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.index_data_dir

    # -- ids

    @staticmethod
    def make_index_id(corpus_hash: str) -> str:
        """Sortable, self-describing build id: UTC timestamp + corpus hash prefix."""
        return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{corpus_hash[:12]}"

    # -- reads

    def _read_json(self, path: str, default):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return default

    def read_pointer(self) -> dict | None:
        """The published pointer, or None when no index has been built yet."""
        return self._read_json(os.path.join(self.root, self.CURRENT_POINTER), None)

    def read_chunks(self) -> list[dict]:
        pointer = self.read_pointer()
        if not pointer:
            return []
        return self._read_json(os.path.join(self.root, pointer["path"], self.F_CHUNKS), [])

    # -- writes

    @staticmethod
    def _write_json_atomic(path: str, payload: dict) -> None:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())  # bytes on disk before the rename publishes them
        os.replace(tmp, path)     # atomic on POSIX

    def persist(self, index_id: str, chunks: list[Chunk], sparse: SparseIndex, dense: DenseIndex,
                corpus_hash: str = "") -> dict:
        """Write every artifact into a hidden staging dir, rename it into place once complete,
        then flip current.json - so a reader never sees a half-built index. The embedder and
        cross-encoder are deliberately not persisted; search loads them itself.
        """
        import faiss
        import joblib
        import numpy as np
        from scipy.sparse import save_npz

        by_id = os.path.join(self.root, self.BY_ID_DIR)
        final_dir = os.path.join(by_id, index_id)
        staging = os.path.join(by_id, f".staging-{index_id}")

        os.makedirs(by_id, exist_ok=True)
        shutil.rmtree(staging, ignore_errors=True)  # debris from a crashed build
        os.makedirs(staging)

        def at(name: str) -> str:
            return os.path.join(staging, name)

        with open(at(self.F_CHUNKS), "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in chunks], f)

        joblib.dump(sparse.vec_word, at(self.F_TFIDF_WORD))
        joblib.dump(sparse.vec_char, at(self.F_TFIDF_CHAR))
        joblib.dump(sparse.vec_title, at(self.F_TFIDF_TITLE))
        save_npz(at(self.F_SPARSE), sparse.sparse_matrix.tocsr())
        joblib.dump(sparse.bm25, at(self.F_BM25))

        np.save(at(self.F_EMBEDDINGS), dense.vectors)
        faiss.write_index(dense.faiss_index, at(self.F_FAISS))

        s = self.settings
        meta = {
            "index_id": index_id,
            "corpus_hash": corpus_hash,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "chunk_count": len(chunks),
            "embedding_dim": int(dense.vectors.shape[1]),
            "embed_model": s.embed_model_name,
            "chunking_version": s.chunking_version,
            "title_weight": TITLE_WEIGHT,
            "source_ids": sorted({c.source_id for c in chunks}),
        }
        self._write_json_atomic(at(self.F_META), meta)

        shutil.rmtree(final_dir, ignore_errors=True)
        os.rename(staging, final_dir)

        self._write_json_atomic(
            os.path.join(self.root, self.CURRENT_POINTER),
            {
                "index_id": index_id,
                "path": os.path.join(self.BY_ID_DIR, index_id),
                "corpus_hash": corpus_hash,
                "built_at": meta["built_at"],
                "chunk_count": meta["chunk_count"],
                "embed_model": s.embed_model_name,
                "chunking_version": s.chunking_version,
            },
        )

        self.prune(current_index_id=index_id)
        return meta

    def prune(self, current_index_id: str) -> None:
        """Keep the newest `index_retention` builds (ids are timestamp-prefixed, so lexicographic
        order is chronological). The live index is never removed.
        """
        keep = self.settings.index_retention
        by_id = os.path.join(self.root, self.BY_ID_DIR)
        if not os.path.isdir(by_id) or keep <= 0:
            return

        builds = sorted(
            d for d in os.listdir(by_id)
            if os.path.isdir(os.path.join(by_id, d)) and not d.startswith(".")
        )
        for stale in builds[:-keep]:
            if stale != current_index_id:
                shutil.rmtree(os.path.join(by_id, stale), ignore_errors=True)

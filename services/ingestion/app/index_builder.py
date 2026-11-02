# ------------------------------------------------------------------------------------------------------
# Script Name: index_builder.py
# Description: Builds the sparse (TF-IDF x3 + BM25) and dense (sentence-transformers + FAISS)
# indexes from a chunk list, and persists them to the shared index volume under an immutable
# index_id, publishing the result by atomically swapping the current.json pointer.
# ------------------------------------------------------------------------------------------------------
# Configuration

import json
import os
import shutil
from dataclasses import asdict
from datetime import datetime, timezone

import faiss
import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from scipy.sparse import hstack, save_npz
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from .chunking import Chunk
from .config import CHUNKING_VERSION, EMBED_MODEL_NAME, INDEX_DATA_DIR, INDEX_RETENTION
from .text_norm import stem_analyser

# ------------------------------------------------------------------------------------------------------
# On-disk artifact names. The search service's index_loader reads these exact filenames -
# treat this block as the contract between the two services.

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

# Title TF-IDF is upweighted before being stacked with the word/char blocks. The search
# service must apply the SAME multiplier to the query side, or the stacked query and
# document vectors are not comparable.
TITLE_WEIGHT = 2.0

# ------------------------------------------------------------------------------------------------------
# Sparse index

def build_sparse_index(chunks: list[Chunk]):

    corpus = [c.text for c in chunks]
    titles = [c.title for c in chunks]

    # min_df=2 prunes terms appearing in a single document, which is the right call on a
    # reasonable corpus but empties the vocabulary (ValueError: "After pruning, no terms
    # remain") on a tiny one. The index starts out small - a handful of READMEs - so relax
    # the threshold rather than crash the first build.
    min_df = 2 if len(corpus) >= 5 else 1

    # TF-IDF vectorizer with stemming
    vw = TfidfVectorizer( # create a TfidfVectorizer instance for word-level TF-IDF vectorization with stemming
        analyzer=stem_analyser,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=min_df,
        max_df=0.9,
        norm="l2",
        lowercase=False,
    )
    vc = TfidfVectorizer( # create a TfidfVectorizer instance for character-level TF-IDF vectorization with stemming
        analyzer="char",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=min_df,
        max_df=0.95,
        norm="l2",
    )
    vt = TfidfVectorizer( # create a TfidfVectorizer instance for title-level TF-IDF vectorization with stemming
        analyzer=stem_analyser,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_df=0.95,
        norm="l2",
        lowercase=False,
    )

    # Fit the vectorizers and transform the corpus and titles into sparse matrices
    Xw = vw.fit_transform(corpus)
    Xc = vc.fit_transform(corpus)
    Xt = vt.fit_transform(titles) * TITLE_WEIGHT
    Xs = hstack([Xw, Xc, Xt], format="csr")

    # Build BM25 index for the corpus
    bm = BM25Okapi([stem_analyser(text) for text in corpus])

    # return the fitted vectorizers, the combined sparse matrix, and the BM25 index
    return {"vec_word": vw, "vec_char": vc, "vec_title": vt, "sparse_matrix": Xs, "bm25": bm}

# ------------------------------------------------------------------------------------------------------
# Dense index

def build_dense_index(chunks: list[Chunk]):
    corpus = [c.text for c in chunks]

    embedder = SentenceTransformer(EMBED_MODEL_NAME) # create a SentenceTransformer instance for generating dense embeddings using the specified model
    vectors = embedder.encode(corpus, batch_size=64, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True) # generate dense embeddings for the corpus using the embedder

    # FAISS requires float32; encode() usually returns it already but normalising the dtype
    # here keeps add()/search() from raising on a float64 array.
    vectors = np.ascontiguousarray(vectors, dtype="float32")

    # vectors are L2-normalised, so inner product == cosine similarity
    index = faiss.IndexFlatIP(vectors.shape[1]) # create a FAISS index for inner product similarity search with the same dimensionality as the generated embeddings
    index.add(vectors) # add the generated embeddings to the FAISS index

    return {"embedder": embedder, "faiss_index": index, "vectors": vectors} # return the embedder, the FAISS index, and the generated embeddings

# ------------------------------------------------------------------------------------------------------
# Persistence

def make_index_id(corpus_hash: str) -> str:
    """Sortable, self-describing build id: UTC timestamp + corpus hash prefix."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{corpus_hash[:12]}"


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = f"{path}.tmp"

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno()) # make sure the bytes are on disk before the rename publishes them

    os.replace(tmp, path) # atomic on POSIX: readers see either the old file or the new one


def persist_index(index_id: str, chunks: list[Chunk], sparse, dense, corpus_hash: str = "") -> dict:
    """Write every artifact for this build, then publish it.

    Artifacts land in a hidden staging directory and are renamed into place only once all
    of them are written, so a search service scanning by-id/ never sees a half-built index.
    current.json is swapped last, and atomically - that pointer flip is the moment the new
    index becomes live.

    The SentenceTransformer itself is deliberately NOT persisted: the search service loads
    it from EMBED_MODEL_NAME. The same goes for the cross-encoder, which is query-dependent
    and only ever runs at serve time.
    """
    root = INDEX_DATA_DIR
    by_id = os.path.join(root, BY_ID_DIR)
    final_dir = os.path.join(by_id, index_id)
    staging_dir = os.path.join(by_id, f".staging-{index_id}")

    os.makedirs(by_id, exist_ok=True)
    shutil.rmtree(staging_dir, ignore_errors=True) # clear any debris from a previous crashed build
    os.makedirs(staging_dir)

    # chunks: plain JSON so the /chunks endpoint and the search service can read them
    # without importing the Chunk dataclass
    with open(os.path.join(staging_dir, F_CHUNKS), "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f)

    # sparse artifacts
    joblib.dump(sparse["vec_word"], os.path.join(staging_dir, F_TFIDF_WORD))
    joblib.dump(sparse["vec_char"], os.path.join(staging_dir, F_TFIDF_CHAR))
    joblib.dump(sparse["vec_title"], os.path.join(staging_dir, F_TFIDF_TITLE))
    save_npz(os.path.join(staging_dir, F_SPARSE), sparse["sparse_matrix"].tocsr())
    joblib.dump(sparse["bm25"], os.path.join(staging_dir, F_BM25))

    # dense artifacts
    np.save(os.path.join(staging_dir, F_EMBEDDINGS), dense["vectors"])
    faiss.write_index(dense["faiss_index"], os.path.join(staging_dir, F_FAISS))

    meta = {
        "index_id": index_id,
        "corpus_hash": corpus_hash,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "chunk_count": len(chunks),
        "embedding_dim": int(dense["vectors"].shape[1]),
        "embed_model": EMBED_MODEL_NAME,
        "chunking_version": CHUNKING_VERSION,
        "title_weight": TITLE_WEIGHT,
        "source_ids": sorted({c.source_id for c in chunks}),
    }
    _write_json_atomic(os.path.join(staging_dir, F_META), meta)

    # all artifacts present - publish the directory, then the pointer
    shutil.rmtree(final_dir, ignore_errors=True)
    os.rename(staging_dir, final_dir)

    _write_json_atomic(
        os.path.join(root, CURRENT_POINTER),
        {
            "index_id": index_id,
            "path": os.path.join(BY_ID_DIR, index_id),
            "corpus_hash": corpus_hash,
            "built_at": meta["built_at"],
            "chunk_count": meta["chunk_count"],
            "embed_model": EMBED_MODEL_NAME,
            "chunking_version": CHUNKING_VERSION,
        },
    )

    _prune_old_indexes(keep=INDEX_RETENTION, current_index_id=index_id)

    return meta


def read_current_pointer() -> dict | None:
    """The published pointer, or None when no index has been built yet."""
    path = os.path.join(INDEX_DATA_DIR, CURRENT_POINTER)

    if not os.path.exists(path):
        return None

    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def read_current_chunks() -> list[dict]:
    """Chunks belonging to the currently published index, as plain dicts."""
    pointer = read_current_pointer()

    if not pointer:
        return []

    path = os.path.join(INDEX_DATA_DIR, pointer["path"], F_CHUNKS)

    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return []


def _prune_old_indexes(keep: int, current_index_id: str) -> None:
    """Keep the newest `keep` builds. Older ones are removed to stop the volume growing
    without bound; the live index is never a candidate, and because index_ids are
    timestamp-prefixed, lexicographic ordering is chronological.
    """
    by_id = os.path.join(INDEX_DATA_DIR, BY_ID_DIR)

    if not os.path.isdir(by_id):
        return

    builds = sorted(
        d for d in os.listdir(by_id)
        if os.path.isdir(os.path.join(by_id, d)) and not d.startswith(".")
    )

    for stale in builds[:-keep] if keep > 0 else []:
        if stale == current_index_id:
            continue
        shutil.rmtree(os.path.join(by_id, stale), ignore_errors=True)

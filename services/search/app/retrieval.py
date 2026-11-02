# ------------------------------------------------------------------------------------------------------
# Script Name: retrieval.py
# Description: Hybrid dense + sparse retrieval with cross-encoder reranking and near-duplicate
# filtering. Ported from legacy/app.py's retrieve()/expand_query()/_minmax() (lines 764-826),
# generalised to operate on a LoadedIndex rather than module-level globals.
# ------------------------------------------------------------------------------------------------------
# Configuration

import numpy as np
from scipy.sparse import hstack
from sklearn.metrics.pairwise import cosine_similarity

from .config import (
    DEDUP_COS_THRESH,
    DENSE_CANDIDATES,
    FINAL_POOL,
    PRF_TITLES_USED,
    PRF_TOP_N,
    RERANK_CHAR_LIMIT,
    W_BM25,
    W_DENSE,
    W_SPARSE,
)
from .index_loader import LoadedIndex
from .text_norm import TOKEN_RE, stem_analyser

# ------------------------------------------------------------------------------------------------------
# Functions

def minmax(scores: np.ndarray) -> np.ndarray:
    """Scale a score vector into [0, 1] so dense/sparse/BM25 (which live on unrelated scales)
    can be linearly combined. A constant vector (zero range) maps to all zeros rather than
    dividing by zero - this only happens on a degenerate corpus (e.g. a single chunk).
    """
    scores = np.asarray(scores, dtype=float)
    lo, hi = scores.min(), scores.max()

    if (hi - lo) < 1e-9:
        return np.zeros_like(scores)

    return (scores - lo) / (hi - lo)


def get_prf_titles(query: str, loaded_index: LoadedIndex, n: int = PRF_TOP_N) -> list[str]:
    """Pseudo-relevance feedback: titles of the top-n chunks by a plain BM25 pass over the
    raw query, used to pull in corpus-specific vocabulary before expansion/rewrite.
    """
    n = min(n, len(loaded_index.chunks))

    if n <= 0:
        return []

    bm_scores = loaded_index.bm25.get_scores(stem_analyser(query))
    top_idxs = np.argsort(bm_scores)[::-1][:n]

    return [loaded_index.chunks[i]["title"] for i in top_idxs]


def expand_query(query: str, synonym_map: dict[str, list[str]], prf_titles: list[str]) -> str:
    """Static fallback expansion: append synonym-map hits for tokens in the query, then the
    top pseudo-relevance-feedback titles. Used whenever LLM-based rewrite isn't requested or
    isn't available.
    """
    extras: list[str] = []

    for token in TOKEN_RE.findall(query.lower()):
        extras += synonym_map.get(token, [])

    expanded = query

    if extras:
        expanded += " " + " ".join(sorted(set(extras)))

    if prf_titles:
        expanded += " " + " ".join(prf_titles[:PRF_TITLES_USED])

    return expanded


def _dense_scores(qx: str, loaded_index: LoadedIndex) -> np.ndarray:
    n = len(loaded_index.chunks)
    q_emb = loaded_index.embedder.encode(
        [qx], normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")

    k = min(DENSE_CANDIDATES, n)
    d_scores, d_idxs = loaded_index.faiss_index.search(q_emb, k)

    scores = np.zeros(n, dtype=float)
    for score, idx in zip(d_scores[0], d_idxs[0]):
        if 0 <= idx < n:
            scores[idx] = float(score)

    return scores


def _sparse_scores(qx: str, loaded_index: LoadedIndex) -> np.ndarray:
    qw = loaded_index.tfidf_word.transform([qx])
    qc = loaded_index.tfidf_char.transform([qx])
    qt = loaded_index.tfidf_title.transform([qx]) * loaded_index.title_weight

    query_vec = hstack([qw, qc, qt], format="csr")

    return cosine_similarity(query_vec, loaded_index.sparse_matrix).ravel()


def retrieve(
    query: str,
    loaded_index: LoadedIndex,
    cross_encoder,
    top_k: int,
    rewritten_query: str | None = None,
    synonym_map: dict[str, list[str]] | None = None,
) -> list[dict]:
    """Full pipeline: PRF -> expand/rewrite -> dense+sparse+BM25 fusion -> cross-encoder
    rerank -> cosine dedup -> top_k.

    rewritten_query, when provided (from rewrite_client.rewrite_query having actually
    rewritten, not fallen back), is used in place of static expand_query for retrieval -
    but the cross-encoder and the returned chunk text always reflect the ORIGINAL query,
    matching legacy's behaviour (expansion/rewrite is a recall aid, not what gets shown).
    """
    n = len(loaded_index.chunks)
    top_k = min(top_k, n)

    if n == 0 or top_k <= 0:
        return []

    prf_titles = get_prf_titles(query, loaded_index)
    qx = rewritten_query if rewritten_query else expand_query(query, synonym_map or {}, prf_titles)

    s_dense = _dense_scores(qx, loaded_index)
    s_sparse = _sparse_scores(qx, loaded_index)
    s_bm25 = np.asarray(loaded_index.bm25.get_scores(stem_analyser(qx)), dtype=float)

    fused = W_DENSE * minmax(s_dense) + W_SPARSE * minmax(s_sparse) + W_BM25 * minmax(s_bm25)

    pool_size = min(FINAL_POOL, n)
    pool_idxs = list(np.argsort(fused)[::-1][:pool_size])

    pairs = [[query, loaded_index.chunks[i]["text"][:RERANK_CHAR_LIMIT]] for i in pool_idxs]
    ce_scores = cross_encoder.predict(pairs, batch_size=32, show_progress_bar=False)

    ranked = sorted(zip(pool_idxs, ce_scores), key=lambda pair: pair[1], reverse=True)

    selected: list[dict] = []
    seen_vecs: list[np.ndarray] = []

    for idx, ce_score in ranked:
        if len(selected) >= top_k:
            break

        vec = loaded_index.embeddings[idx]

        # near-duplicate filter: skip a candidate that's essentially the same chunk as one
        # already selected (e.g. two overlapping windows of the same document)
        if any(float(np.dot(vec, seen)) >= DEDUP_COS_THRESH for seen in seen_vecs):
            continue

        selected.append(
            {
                "chunk": loaded_index.chunks[idx],
                "score": float(ce_score),
                "fused_score": float(fused[idx]),
                "idx": int(idx),
            }
        )
        seen_vecs.append(vec)

    return selected

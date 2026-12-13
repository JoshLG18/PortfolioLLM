# ------------------------------------------------------------------------------------------------------
# Script Name: retrieval.py
# Description: Hybrid dense + sparse retrieval with cross-encoder reranking and near-duplicate
# filtering. Scorers are small classes sharing one interface; HybridRetriever fuses them.
# ------------------------------------------------------------------------------------------------------

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .index_loader import LoadedIndex
from .text_norm import TOKEN_RE, stem_analyser


def minmax(scores) -> np.ndarray:
    """Scale into [0, 1] so unrelated score scales can be combined. A constant vector (zero
    range, e.g. a single chunk) maps to zeros rather than dividing by zero.
    """
    scores = np.asarray(scores, dtype=float)
    lo, hi = scores.min(), scores.max()
    if (hi - lo) < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


class QueryExpander:
    """Static query expansion: pseudo-relevance-feedback titles plus synonym-map hits."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def prf_titles(self, query: str, index: LoadedIndex) -> list[str]:
        """Titles of the top-n chunks by a plain BM25 pass over the raw query."""
        n = min(self.settings.prf_top_n, len(index.chunks))
        if n <= 0:
            return []
        scores = index.bm25.get_scores(stem_analyser(query))
        return [index.chunks[i]["title"] for i in np.argsort(scores)[::-1][:n]]

    def expand(self, query: str, prf_titles: list[str]) -> str:
        extras: list[str] = []
        for token in TOKEN_RE.findall(query.lower()):
            extras += self.settings.synonym_map.get(token, [])

        expanded = query
        if extras:
            expanded += " " + " ".join(sorted(set(extras)))
        if prf_titles:
            expanded += " " + " ".join(prf_titles[: self.settings.prf_titles_used])
        return expanded


class Scorer(ABC):
    """Scores every chunk in an index for a query."""

    @abstractmethod
    def score(self, query: str, index: LoadedIndex) -> np.ndarray: ...


class DenseScorer(Scorer):
    def __init__(self, candidates: int):
        self.candidates = candidates

    def score(self, query, index):
        n = len(index.chunks)
        q = index.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        d_scores, d_idxs = index.faiss_index.search(q, min(self.candidates, n))

        scores = np.zeros(n, dtype=float)
        for score, idx in zip(d_scores[0], d_idxs[0]):
            if 0 <= idx < n:
                scores[idx] = float(score)
        return scores


class SparseScorer(Scorer):
    def score(self, query, index):
        from scipy.sparse import hstack
        from sklearn.metrics.pairwise import cosine_similarity

        vec = hstack(
            [
                index.tfidf_word.transform([query]),
                index.tfidf_char.transform([query]),
                index.tfidf_title.transform([query]) * index.title_weight,  # same multiplier as ingestion
            ],
            format="csr",
        )
        return cosine_similarity(vec, index.sparse_matrix).ravel()


class Bm25Scorer(Scorer):
    def score(self, query, index):
        return np.asarray(index.bm25.get_scores(stem_analyser(query)), dtype=float)


@dataclass
class RetrievalResult:
    chunk: dict
    score: float        # cross-encoder score
    fused_score: float
    idx: int


class HybridRetriever:
    def __init__(self, settings: Settings, cross_encoder, expander: QueryExpander | None = None,
                 scorers: list[tuple[Scorer, float]] | None = None):
        self.settings = settings
        self.cross_encoder = cross_encoder
        self.expander = expander or QueryExpander(settings)
        self.scorers = scorers or [
            (DenseScorer(settings.dense_candidates), settings.w_dense),
            (SparseScorer(), settings.w_sparse),
            (Bm25Scorer(), settings.w_bm25),
        ]

    def retrieve(self, query: str, index: LoadedIndex, top_k: int,
                 rewritten_query: str | None = None) -> list[RetrievalResult]:
        """PRF -> expand/rewrite -> fused scoring -> cross-encoder rerank -> cosine dedup -> top_k.

        The cross-encoder always judges the ORIGINAL query: expansion/rewrite is a recall aid,
        not what gets shown.
        """
        n = len(index.chunks)
        top_k = min(top_k, n)
        if n == 0 or top_k <= 0:
            return []

        qx = rewritten_query or self.expander.expand(query, self.expander.prf_titles(query, index))

        fused = sum(weight * minmax(scorer.score(qx, index)) for scorer, weight in self.scorers)

        pool = list(np.argsort(fused)[::-1][: min(self.settings.final_pool, n)])
        pairs = [[query, index.chunks[i]["text"][: self.settings.rerank_char_limit]] for i in pool]
        ce_scores = self.cross_encoder.predict(pairs)

        return self._select(sorted(zip(pool, ce_scores), key=lambda p: p[1], reverse=True), index, fused, top_k)

    def _select(self, ranked, index: LoadedIndex, fused, top_k: int) -> list[RetrievalResult]:
        selected: list[RetrievalResult] = []
        seen: list[np.ndarray] = []

        for idx, ce_score in ranked:
            if len(selected) >= top_k:
                break

            vec = index.embeddings[idx]
            # near-duplicate filter, e.g. two overlapping windows of the same document
            if any(float(np.dot(vec, s)) >= self.settings.dedup_cos_thresh for s in seen):
                continue

            selected.append(RetrievalResult(index.chunks[idx], float(ce_score), float(fused[idx]), int(idx)))
            seen.append(vec)

        return selected

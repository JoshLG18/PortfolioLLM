import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Env, Settings
from app.index_loader import IndexNotReadyError, LoadedIndex
from app.index_manager import IndexManager
from app.retrieval import HybridRetriever, QueryExpander, Scorer, minmax
from app.service import IndexNotLoaded, InvalidRequest, SearchService

S = Settings()


class FakeBM25:
    def get_scores(self, tokens): return np.array([0.1, 0.9, 0.5])


def make_index(index_id="i1", embeddings=None):
    chunks = [
        {"chunk_id": f"c{i}", "source_type": "github_readme", "source_id": "o/r", "title": f"T{i}", "text": f"text {i}", "href": None}
        for i in range(3)
    ]
    emb = np.eye(3, dtype="float32") if embeddings is None else embeddings
    return LoadedIndex(index_id, {}, chunks, None, None, None, None, FakeBM25(), emb, None, None)


class FixedScorer(Scorer):
    def __init__(self, scores): self.scores = np.array(scores, dtype=float)
    def score(self, query, index): return self.scores


class FakeCE:
    def __init__(self, scores): self.scores = scores
    def predict(self, pairs): return self.scores[: len(pairs)]


def retriever(fused=(0.1, 0.9, 0.5), ce=(0.2, 0.3, 0.9)):
    return HybridRetriever(S, FakeCE(list(ce)), scorers=[(FixedScorer(fused), 1.0)])


def test_minmax_constant_and_scaling():
    assert minmax([2, 2, 2]).tolist() == [0, 0, 0]
    assert minmax([0, 5, 10]).tolist() == [0, 0.5, 1]


def test_expander_synonyms_and_prf():
    e = QueryExpander(S)
    out = e.expand("my CV", ["Title A", "Title B", "Title C"])
    assert "resume" in out and "Title A Title B" in out and "Title C" not in out
    assert e.prf_titles("q", make_index())[0] == "T1"


def test_env_numeric_fallbacks():
    assert Env({"X": "bad"}).float("X", 1.5) == 1.5 and Env({"X": ""}).int("X", 4) == 4
    assert Settings.from_env({"DEFAULT_TOP_K": "9"}).default_top_k == 9


def test_retrieve_reranks_by_cross_encoder_and_limits():
    res = retriever().retrieve("q", make_index(), top_k=2)
    # candidate pool is ordered by fused score (c1, c2, c0); CE scores are assigned in that order,
    # so the cross-encoder's 0.9 lands on c0 and reranking promotes it above the fused leader
    assert [r.chunk["chunk_id"] for r in res] == ["c0", "c2"]
    assert res[0].score == 0.9 and res[0].fused_score == 0.0  # min-max normalised


def test_retrieve_dedups_near_duplicates():
    emb = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="float32")
    res = retriever(ce=(0.9, 0.8, 0.1)).retrieve("q", make_index(embeddings=emb), top_k=3)
    assert [r.idx for r in res].count(0) + [r.idx for r in res].count(1) == 1  # duplicate pair collapsed


def test_retrieve_empty_and_uses_rewrite():
    r = retriever()
    assert r.retrieve("q", make_index(), top_k=0) == []
    seen = []
    class Spy(Scorer):
        def score(self, query, index): seen.append(query); return np.array([1.0, 0.0, 0.0])
    HybridRetriever(S, FakeCE([1, 1, 1]), scorers=[(Spy(), 1.0)]).retrieve("orig", make_index(), 1, rewritten_query="rewritten")
    assert seen == ["rewritten"]


# ---- IndexManager

class FakeLoader:
    def __init__(self, index=None, error=None, new=True):
        self.index, self.error, self.new = index, error, new
    def has_new_index(self, current_id): return self.new
    def load(self):
        if self.error: raise self.error
        return self.index


def test_manager_loads_and_reports_change():
    m = IndexManager(FakeLoader(make_index()), S)
    assert m.current is None and m.health()["status"] == "degraded"
    assert m.reload(force=True) is True and m.current.index_id == "i1"
    assert m.reload(force=True) is False  # same id
    assert m.health()["chunk_count"] == 3


def test_manager_keeps_old_index_on_failure():
    loader = FakeLoader(make_index())
    m = IndexManager(loader, S)
    m.reload(force=True)
    loader.error = RuntimeError("corrupt")
    assert m.reload(force=True) is False and m.current.index_id == "i1" and "corrupt" in m.load_error
    loader.error = IndexNotReadyError("pruned")
    m.reload(force=True)
    assert m.load_error == "pruned"


def test_manager_skips_load_when_nothing_new():
    m = IndexManager(FakeLoader(make_index(), new=False), S)
    assert m.reload(force=False) is False and m.current is None


# ---- SearchService + HTTP

class FakeRewriter:
    def rewrite(self, q, titles): return "rewritten " + q, True


def make_service(loaded=True, **kw):
    mgr = IndexManager(FakeLoader(make_index()), S)
    if loaded:
        mgr.reload(force=True)
    return SearchService(mgr, retriever(), FakeRewriter(), S)


def test_service_validation():
    with pytest.raises(IndexNotLoaded):
        make_service(loaded=False).search({"query": "q"})
    with pytest.raises(InvalidRequest):
        make_service().search({"query": "  "})
    with pytest.raises(InvalidRequest):
        make_service().search({"query": "q", "top_k": "abc"})


def test_service_response_shape_and_rewrite():
    out = make_service().search({"query": "q", "top_k": 2, "rewrite_query": True})
    assert out["rewritten"] is True and out["query_used"] == "rewritten q"
    assert [r["index"] for r in out["results"]] == [1, 2] and out["results"][0]["chunk_id"] == "c0"
    assert make_service().search({"query": "q"})["rewritten"] is False


def test_top_k_clamped():
    assert len(make_service().search({"query": "q", "top_k": 999})["results"]) <= 3


def test_http_adapter(monkeypatch):
    monkeypatch.setattr(main, "service", make_service())
    monkeypatch.setattr(main, "indexes", make_service().indexes)
    c = TestClient(main.app, raise_server_exceptions=False)
    assert c.post("/search", json={"query": "q"}).status_code == 200
    assert c.post("/search", json={"query": ""}).status_code == 422
    monkeypatch.setattr(main, "service", make_service(loaded=False))
    assert c.post("/search", json={"query": "q"}).status_code == 503

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from app import main
from app.gemini_client import LanguageModel
from app.prompts import PromptBuilder
from app.quota import QuotaTracker
from app.service import GenerationService, QuotaExceeded


class FakeModel(LanguageModel):
    name = "fake"

    def __init__(self, reply="", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def generate(self, prompt, temperature=0.3):
        self.calls.append((prompt, temperature))
        if self.error:
            raise self.error
        return self.reply


def make_service(tmp_path, reply="", error=None, limit=2):
    return GenerationService(FakeModel(reply, error), QuotaTracker(limit, str(tmp_path / "q.json")))


# ---- PromptBuilder

def test_rewrite_prompt_contains_query_and_titles():
    p = PromptBuilder().build_rewrite("cv", ["Dissertation", "Resume"])
    assert "Query: cv" in p and "- Dissertation" in p and "- Resume" in p


def test_rewrite_prompt_handles_no_titles():
    assert "(none)" in PromptBuilder().build_rewrite("rag", [])


def test_answer_prompt_truncates_sources():
    p = PromptBuilder().build_answer("q?", [{"index": 1, "title": "T", "text": "x" * 5000}])
    assert "[Source 1] T" in p and "x" * 2001 not in p


# ---- QuotaTracker

def test_quota_counts_and_exhausts(tmp_path):
    q = QuotaTracker(2, str(tmp_path / "q.json"))
    assert q.remaining == 2 and not q.exhausted
    q.increment(); q.increment()
    assert q.remaining == 0 and q.exhausted


def test_quota_resets_on_new_day(tmp_path):
    path = tmp_path / "q.json"
    path.write_text('{"date": "2000-01-01", "count": 99}')
    assert QuotaTracker(5, str(path)).remaining == 5


def test_quota_survives_corrupt_file(tmp_path):
    path = tmp_path / "q.json"
    path.write_text("{not json")
    assert QuotaTracker(5, str(path)).remaining == 5


# ---- GenerationService

def test_answer_increments_quota(tmp_path):
    s = make_service(tmp_path, reply="hello")
    out = s.answer("q", [{"index": 1, "title": "t", "text": "x"}])
    assert out["answer"] == "hello" and out["quota"]["remaining"] == 1


def test_answer_blocked_when_exhausted(tmp_path):
    s = make_service(tmp_path, reply="x", limit=1)
    s.answer("q", [])
    try:
        s.answer("q", [])
        assert False, "expected QuotaExceeded"
    except QuotaExceeded:
        pass


def test_rewrite_first_line_unquoted(tmp_path):
    s = make_service(tmp_path, reply='"resume cv"\nextra')
    assert s.rewrite_query("cv", []) == "resume cv"


def test_rewrite_failure_and_empty_output_return_empty(tmp_path):
    assert make_service(tmp_path, error=RuntimeError("down")).rewrite_query("cv", []) == ""
    assert make_service(tmp_path, reply="").rewrite_query("cv", []) == ""


def test_rewrite_does_not_use_quota(tmp_path):
    s = make_service(tmp_path, reply="x")
    s.rewrite_query("cv", [])
    assert s.quota.used == 0


# ---- HTTP adapter

def test_http_rewrite(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "service", make_service(tmp_path, reply="resume"))
    c = TestClient(main.app)
    assert c.post("/rewrite-query", json={"query": "cv"}).json() == {"rewritten_query": "resume"}
    assert c.post("/rewrite-query", json={"query": " "}).status_code == 422


def test_http_generate_429(tmp_path, monkeypatch):
    s = make_service(tmp_path, reply="x", limit=0)
    monkeypatch.setattr(main, "service", s)
    r = TestClient(main.app).post("/generate", json={"question": "q", "sources": []})
    assert r.status_code == 429 and r.json()["detail"]["error"] == "quota_exceeded"


def test_http_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "service", make_service(tmp_path))
    body = TestClient(main.app).get("/quota").json()
    assert body["limit"] == 2 and "resets_at" in body

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from app import main
from app.prompts import build_rewrite_prompt

client = TestClient(main.app)


def test_prompt_contains_query_and_titles():
    p = build_rewrite_prompt("cv", ["Dissertation", "Resume"])
    assert "Query: cv" in p and "- Dissertation" in p and "- Resume" in p


def test_prompt_handles_no_titles():
    assert "(none)" in build_rewrite_prompt("rag", [])


def test_rewrite_returns_first_line_unquoted(monkeypatch):
    monkeypatch.setattr(main, "gemini_generate", lambda prompt, t: '"resume cv curriculum vitae"\nextra')
    r = client.post("/rewrite-query", json={"query": "cv"})
    assert r.status_code == 200
    assert r.json() == {"rewritten_query": "resume cv curriculum vitae"}


def test_rewrite_empty_query_rejected():
    assert client.post("/rewrite-query", json={"query": "  "}).status_code == 422


def test_rewrite_gemini_failure_returns_empty(monkeypatch):
    def boom(*a): raise RuntimeError("down")
    monkeypatch.setattr(main, "gemini_generate", boom)
    assert client.post("/rewrite-query", json={"query": "cv"}).json() == {"rewritten_query": ""}


def test_rewrite_empty_model_output(monkeypatch):
    monkeypatch.setattr(main, "gemini_generate", lambda p, t: "")
    assert client.post("/rewrite-query", json={"query": "cv"}).json() == {"rewritten_query": ""}


def test_rewrite_does_not_use_quota(monkeypatch):
    called = []
    monkeypatch.setattr(main, "increment_quota", lambda: called.append(1))
    monkeypatch.setattr(main, "gemini_generate", lambda p, t: "x")
    client.post("/rewrite-query", json={"query": "cv"})
    assert not called

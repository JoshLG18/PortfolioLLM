import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import httpx
from app import rewrite_client


class Resp:
    def __init__(self, body, status=200): self.body, self.status = body, status
    def raise_for_status(self):
        if self.status >= 400: raise httpx.HTTPStatusError("x", request=None, response=None)
    def json(self): return self.body


def test_success(monkeypatch):
    monkeypatch.setattr(rewrite_client.httpx, "post", lambda *a, **k: Resp({"rewritten_query": " resume cv "}))
    assert rewrite_client.rewrite_query("cv", []) == ("resume cv", True)


def test_empty_rewrite_falls_back(monkeypatch):
    monkeypatch.setattr(rewrite_client.httpx, "post", lambda *a, **k: Resp({"rewritten_query": ""}))
    assert rewrite_client.rewrite_query("cv", []) == ("cv", False)


def test_http_error_falls_back(monkeypatch):
    monkeypatch.setattr(rewrite_client.httpx, "post", lambda *a, **k: Resp({}, 500))
    assert rewrite_client.rewrite_query("cv", []) == ("cv", False)


def test_network_error_falls_back(monkeypatch):
    def boom(*a, **k): raise httpx.ConnectError("no")
    monkeypatch.setattr(rewrite_client.httpx, "post", boom)
    assert rewrite_client.rewrite_query("cv", []) == ("cv", False)

import httpx

from app import rewrite_client
from app.rewrite_client import RewriteClient


class Resp:
    def __init__(self, body, status=200): self.body, self.status = body, status
    def raise_for_status(self):
        if self.status >= 400: raise httpx.HTTPStatusError("x", request=None, response=None)
    def json(self): return self.body


def client(monkeypatch, post):
    monkeypatch.setattr(rewrite_client.httpx, "post", post)
    return RewriteClient("http://gen")


def test_success(monkeypatch):
    c = client(monkeypatch, lambda *a, **k: Resp({"rewritten_query": " resume cv "}))
    assert c.rewrite("cv", []) == ("resume cv", True)


def test_fallbacks(monkeypatch):
    assert client(monkeypatch, lambda *a, **k: Resp({"rewritten_query": ""})).rewrite("cv", []) == ("cv", False)
    assert client(monkeypatch, lambda *a, **k: Resp({"rewritten_query": None})).rewrite("cv", []) == ("cv", False)
    assert client(monkeypatch, lambda *a, **k: Resp({}, 500)).rewrite("cv", []) == ("cv", False)

    def boom(*a, **k): raise httpx.ConnectError("no")
    assert client(monkeypatch, boom).rewrite("cv", []) == ("cv", False)

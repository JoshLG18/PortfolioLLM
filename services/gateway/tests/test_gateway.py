import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.proxy import ROUTES

KEY = "s3cret"
H = {"x-api-key": KEY}


def build(handler, key=KEY):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TestClient(create_app(Settings(api_key=key), client))


def echo(request: httpx.Request):
    return httpx.Response(200, json={"url": str(request.url), "method": request.method, "body": request.content.decode()})


def test_requires_key():
    c = build(echo)
    assert c.post("/search", json={"query": "q"}).status_code == 401
    assert c.post("/search", json={"query": "q"}, headers={"x-api-key": "wrong"}).status_code == 401


def test_fails_closed_without_configured_key():
    r = build(echo, key="").post("/search", json={}, headers=H)
    assert r.status_code == 503 and r.json()["error"] == "gateway_misconfigured"
    assert build(echo, key="").post("/search", json={}, headers={"x-api-key": ""}).status_code == 503


def test_forwards_to_the_right_upstream_and_preserves_body():
    c = build(echo)
    out = c.post("/search", json={"query": "q"}, headers=H).json()
    assert out["url"] == "http://127.0.0.1:8002/search" and '"query"' in out["body"]
    assert c.post("/generate", json={"question": "q"}, headers=H).json()["url"] == "http://127.0.0.1:8003/generate"
    assert c.get("/quota", headers=H).json()["url"] == "http://127.0.0.1:8003/quota"
    assert c.get("/header", headers=H).json()["url"] == "http://127.0.0.1:8001/header"
    assert c.get("/ingest/status", headers=H).json()["url"] == "http://127.0.0.1:8001/ingest/status"


def test_upstream_status_and_body_pass_through():
    c = build(lambda r: httpx.Response(429, json={"detail": {"error": "quota_exceeded"}}))
    r = c.post("/generate", json={}, headers=H)
    assert r.status_code == 429 and r.json()["detail"]["error"] == "quota_exceeded"


def test_upstream_down_is_502():
    def boom(request): raise httpx.ConnectError("refused")
    r = build(boom).get("/quota", headers=H)
    assert r.status_code == 502 and r.json()["error"] == "upstream_unavailable"


def test_non_json_upstream_is_502():
    assert build(lambda r: httpx.Response(200, text="<html>")).get("/quota", headers=H).status_code == 502


def test_internal_endpoints_are_not_exposed():
    c = build(echo)
    for method, path in [("post", "/ingest/rebuild"), ("get", "/chunks"), ("get", "/sources"),
                         ("post", "/search/reload"), ("post", "/rewrite-query"), ("post", "/header/refresh")]:
        assert getattr(c, method)(path, headers=H).status_code in (404, 405), path


def test_oversized_body_rejected():
    r = build(echo).post("/search", content=b"x" * (65 * 1024), headers=H)
    assert r.status_code == 413


def test_allowlist_is_exactly_the_five_routes():
    assert {(r.method, r.path) for r in ROUTES} == {
        ("POST", "/search"), ("POST", "/generate"), ("GET", "/quota"), ("GET", "/header"), ("GET", "/ingest/status")}


def test_health_is_public():
    assert build(echo).get("/health").status_code == 200

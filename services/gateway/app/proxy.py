# ------------------------------------------------------------------------------------------------------
# Script Name: proxy.py
# Description: The gateway is the single public entry point in front of the internal services. It
# forwards ONLY an allowlist of routes (never /ingest/rebuild, /chunks, /sources, /search/reload,
# /rewrite-query), mirrors their paths, and requires a shared secret.
# ------------------------------------------------------------------------------------------------------

import hmac
from dataclasses import dataclass

import httpx

from .config import Settings


@dataclass(frozen=True)
class Route:
    method: str
    path: str          # same path publicly and on the upstream service
    upstream: str      # "ingestion" | "search" | "generation"
    timeout: float


ROUTES: tuple[Route, ...] = (
    Route("POST", "/search", "search", 30.0),
    Route("POST", "/generate", "generation", 90.0),  # Gemini is the slow step
    Route("GET", "/quota", "generation", 10.0),
    Route("GET", "/header", "ingestion", 30.0),
    Route("GET", "/ingest/status", "ingestion", 10.0),
)


class GatewayMisconfigured(Exception):
    pass


class ApiKeyGuard:
    def __init__(self, expected: str):
        self.expected = expected

    def allows(self, provided: str | None) -> bool:
        if not self.expected:
            raise GatewayMisconfigured("GATEWAY_API_KEY is not set")
        # constant-time compare so the key can't be recovered by timing
        return hmac.compare_digest((provided or "").encode(), self.expected.encode())


class UpstreamProxy:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client

    async def forward(self, route: Route, body: bytes | None) -> tuple[int, object]:
        """Returns (status, JSON payload). Network failures become a 502 with an error body."""
        url = self.settings.upstream_url(route.upstream) + route.path
        try:
            response = await self.client.request(
                route.method, url, content=body,
                headers={"Content-Type": "application/json"} if body else None,
                timeout=route.timeout,
            )
        except httpx.HTTPError as e:
            return 502, {"error": "upstream_unavailable", "detail": f"{route.upstream}: {type(e).__name__}"}

        try:
            return response.status_code, response.json()
        except ValueError:
            return 502, {"error": "upstream_invalid_response", "detail": f"{route.upstream} returned non-JSON"}

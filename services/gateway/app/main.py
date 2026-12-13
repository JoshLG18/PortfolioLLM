# ------------------------------------------------------------------------------------------------------
# Script Name: main.py
# Description: FastAPI app for the gateway. create_app() takes its collaborators so tests can
# inject a fake upstream.
# ------------------------------------------------------------------------------------------------------

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Settings
from .proxy import ROUTES, ApiKeyGuard, GatewayMisconfigured, Route, UpstreamProxy


def create_app(settings: Settings | None = None, client: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    guard = ApiKeyGuard(settings.api_key)
    proxy = UpstreamProxy(settings, client or httpx.AsyncClient())

    app = FastAPI(title="gateway", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    def root():
        return {"service": "portfolio-rag-gateway", "status": "ok"}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    def make_handler(route: Route):
        async def handler(request: Request):
            try:
                if not guard.allows(request.headers.get("x-api-key")):
                    return JSONResponse({"error": "unauthorized"}, status_code=401)
            except GatewayMisconfigured as e:
                return JSONResponse({"error": "gateway_misconfigured", "detail": str(e)}, status_code=503)

            body = None
            if route.method == "POST":
                body = await request.body()
                if len(body) > settings.max_body_bytes:
                    return JSONResponse({"error": "payload_too_large"}, status_code=413)

            status, payload = await proxy.forward(route, body)
            return JSONResponse(payload, status_code=status)

        return handler

    for route in ROUTES:
        app.add_api_route(route.path, make_handler(route), methods=[route.method])

    return app


app = create_app()

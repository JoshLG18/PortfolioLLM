# ------------------------------------------------------------------------------------------------------
# Script Name: config.py
# Description: Immutable Settings for the gateway, built from environment variables.
# ------------------------------------------------------------------------------------------------------

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    api_key: str = ""   # empty => the gateway refuses every request (fail closed)
    ingestion_url: str = "http://127.0.0.1:8001"
    search_url: str = "http://127.0.0.1:8002"
    generation_url: str = "http://127.0.0.1:8003"
    max_body_bytes: int = 64 * 1024

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ

        def get(name: str, default: str) -> str:
            return env.get(name, "").strip() or default

        d = cls
        return cls(
            api_key=get("GATEWAY_API_KEY", ""),
            ingestion_url=get("INGESTION_SERVICE_URL", d.ingestion_url),
            search_url=get("SEARCH_SERVICE_URL", d.search_url),
            generation_url=get("GENERATION_SERVICE_URL", d.generation_url),
        )

    def upstream_url(self, name: str) -> str:
        return {"ingestion": self.ingestion_url, "search": self.search_url, "generation": self.generation_url}[name]

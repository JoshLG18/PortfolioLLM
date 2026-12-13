# ------------------------------------------------------------------------------------------------------
# Script Name: config.py
# Description: Immutable Settings object built from environment variables.
#
# docker-compose forwards variables as `- FOO=${FOO}`, which sets FOO to the EMPTY STRING when
# unset on the host rather than leaving it absent. os.environ.get(name, default) would then
# return "" and the default would never apply, so empty is treated as absent here.
# ------------------------------------------------------------------------------------------------------

import os
from dataclasses import dataclass, field


class Env:
    """Typed accessors over an environment mapping (injectable for tests)."""

    def __init__(self, environ: dict[str, str] | None = None):
        self._environ = os.environ if environ is None else environ

    def str(self, name: str, default: str = "") -> str:
        return self._environ.get(name, "").strip() or default

    def int(self, name: str, default: int) -> int:
        try:
            return int(self.str(name, str(default)))
        except ValueError:
            return default

    def bool(self, name: str, default: bool) -> bool:
        raw = self.str(name, "")
        return default if not raw else raw.lower() not in ("0", "false", "no")

    def list(self, name: str) -> list[str]:
        return [part.strip() for part in self.str(name).split(",") if part.strip()]


@dataclass(frozen=True)
class Settings:
    # Chunking. Bump chunking_version whenever chunking logic or the embed model changes, to
    # force a rebuild even when source content hashes are otherwise unchanged.
    chunk_words: int = 800
    chunk_overlap_words: int = 100
    min_chars: int = 60
    chunking_version: str = "v3"

    embed_model_name: str = "sentence-transformers/all-mpnet-base-v2"

    # GitHub sources
    github_repos: list[str] = field(default_factory=list)
    github_token: str | None = None
    website_repo: str = "JoshLG18/PortfolioWebsite"
    website_branch: str = "main"
    attachments_path: str = "attachments"
    website_index_path: str = "index.html"
    website_url: str = ""
    header_cache_ttl_seconds: int = 21600

    # Storage
    index_data_dir: str = "/data/index"
    github_cache_dir: str = "/data/cache"
    index_retention: int = 3

    # Peers / lifecycle
    search_service_url: str = "http://search:8000"
    rebuild_on_startup: bool = True

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Settings":
        env = Env(environ)
        website_repo = env.str("PORTFOLIO_WEBSITE_REPO", cls.website_repo)
        owner, _, repo_name = website_repo.partition("/")

        return cls(
            embed_model_name=env.str("EMBED_MODEL_NAME", cls.embed_model_name),
            github_repos=env.list("GITHUB_REPOS"),
            github_token=env.str("GITHUB_TOKEN") or None,
            website_repo=website_repo,
            website_branch=env.str("PORTFOLIO_WEBSITE_BRANCH", cls.website_branch),
            attachments_path=env.str("PORTFOLIO_ATTACHMENTS_PATH", cls.attachments_path),
            website_index_path=env.str("PORTFOLIO_WEBSITE_INDEX_PATH", cls.website_index_path),
            # Public URL the scraped index.html's relative links resolve against; defaults to the
            # standard GitHub Pages project-site URL, override for a custom domain.
            website_url=env.str(
                "PORTFOLIO_WEBSITE_URL",
                f"https://{owner.lower()}.github.io/{repo_name}/" if owner and repo_name else "",
            ),
            header_cache_ttl_seconds=env.int("GITHUB_CACHE_TTL_SECONDS", cls.header_cache_ttl_seconds),
            index_data_dir=env.str("INDEX_DATA_DIR", cls.index_data_dir),
            github_cache_dir=env.str("GITHUB_CACHE_DIR", cls.github_cache_dir),
            index_retention=env.int("INDEX_RETENTION", cls.index_retention),
            search_service_url=env.str("SEARCH_SERVICE_URL", cls.search_service_url),
            rebuild_on_startup=env.bool("REBUILD_ON_STARTUP", True),
        )

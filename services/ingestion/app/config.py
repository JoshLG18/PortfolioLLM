import os

# ------------------------------------------------------------------------------------------------------
# Env helpers
#
# docker-compose forwards variables as `- FOO=${FOO}`, which sets FOO to the EMPTY STRING
# when it is unset on the host rather than leaving it absent. os.environ.get(name, default)
# then returns "" and the default never applies. _env treats empty as absent, so a missing
# host variable falls back to the default declared here.
# ------------------------------------------------------------------------------------------------------

def _env(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


# ------------------------------------------------------------------------------------------------------
# Chunking

CHUNK_WORDS = 800
MIN_CHARS = 60
CHUNK_OVERLAP_WORDS = 100

# Bump this whenever chunking logic or EMBED_MODEL_NAME changes, to force a
# rebuild even when source content hashes are otherwise unchanged.
CHUNKING_VERSION = "v1"

# ------------------------------------------------------------------------------------------------------
# Models

EMBED_MODEL_NAME = _env("EMBED_MODEL_NAME", "sentence-transformers/all-mpnet-base-v2")

# ------------------------------------------------------------------------------------------------------
# GitHub sources

GITHUB_REPOS = [r.strip() for r in _env("GITHUB_REPOS", "").split(",") if r.strip()]
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip() or None

PORTFOLIO_WEBSITE_REPO = _env("PORTFOLIO_WEBSITE_REPO", "JoshLG18/PortfolioWebsite")
PORTFOLIO_WEBSITE_BRANCH = _env("PORTFOLIO_WEBSITE_BRANCH", "main")
PORTFOLIO_ATTACHMENTS_PATH = _env("PORTFOLIO_ATTACHMENTS_PATH", "attachments")
PORTFOLIO_WEBSITE_INDEX_PATH = _env("PORTFOLIO_WEBSITE_INDEX_PATH", "index.html")

# Public URL the scraped index.html's relative links (photo src, "#projects" anchors,
# "attachments/CV.pdf") resolve against. Defaults to the standard GitHub Pages project-site
# URL for PORTFOLIO_WEBSITE_REPO; override if the repo serves from a custom domain instead.
_owner, _, _repo_name = PORTFOLIO_WEBSITE_REPO.partition("/")
PORTFOLIO_WEBSITE_URL = _env(
    "PORTFOLIO_WEBSITE_URL",
    f"https://{_owner.lower()}.github.io/{_repo_name}/" if _owner and _repo_name else "",
)

# Max age of the scraped portfolio header before header_fetch re-requests it. Document
# caching in the ingest path is sha-based (see github_docs), so this applies to the
# header scrape only.
GITHUB_CACHE_TTL_SECONDS = _env_int("GITHUB_CACHE_TTL_SECONDS", 21600)

# ------------------------------------------------------------------------------------------------------
# Storage

INDEX_DATA_DIR = _env("INDEX_DATA_DIR", "/data/index")
GITHUB_CACHE_DIR = _env("GITHUB_CACHE_DIR", "/data/cache")

# How many historical index builds to keep under by-id/ before pruning the oldest.
# More than one so a running search service holding an older index_id keeps working
# across a rebuild.
INDEX_RETENTION = _env_int("INDEX_RETENTION", 3)

# ------------------------------------------------------------------------------------------------------
# Peers

SEARCH_SERVICE_URL = _env("SEARCH_SERVICE_URL", "http://search:8000")

# Rebuild the index automatically on service startup. The rebuild runs in the background
# so /health comes up immediately; search polls current.json and picks the index up when
# it lands.
REBUILD_ON_STARTUP = _env("REBUILD_ON_STARTUP", "true").lower() not in ("0", "false", "no")

# ------------------------------------------------------------------------------------------------------
# Retrieval

# TODO: migrate from app.py SYNONYM_MAP
SYNONYM_MAP: dict[str, list[str]] = {}

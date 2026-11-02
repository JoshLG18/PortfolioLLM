# ------------------------------------------------------------------------------------------------------
# Script Name: header_fetch.py
# Description: Scrapes name/role/photo/CTAs/stats from the portfolio website's index.html so the
# frontend's hero section stays in sync with the real site instead of hardcoding a copy that
# drifts stale. Returns structured data, NOT raw HTML/CSS - the scraped markup is styled for an
# entirely different page (a Streamlit/trading-platform theme at one point, now this site's own
# theme) and injecting its CSS into our own page would fight our styling rather than inherit it.
# ------------------------------------------------------------------------------------------------------
# Configuration

import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .config import (
    GITHUB_CACHE_TTL_SECONDS,
    PORTFOLIO_WEBSITE_BRANCH,
    PORTFOLIO_WEBSITE_INDEX_PATH,
    PORTFOLIO_WEBSITE_REPO,
    PORTFOLIO_WEBSITE_URL,
)
from .github_client import fetch_file_meta, fetch_text

# ------------------------------------------------------------------------------------------------------
# Types

@dataclass
class Cta:
    label: str
    href: str


@dataclass
class HeaderFetchResult:
    name: str
    eyebrow: str          # e.g. "Bloomberg" - the .hero-eyebrow line
    role: str              # e.g. "Data Engineer & C++ Software Engineer | Bloomberg | ..."
    photo_url: str | None
    ctas: list[Cta] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)   # {"projects": 11, "featured": 4}
    source_url: str = ""
    fetched_at: str = ""
    stale: bool = False

    def as_dict(self) -> dict:
        d = asdict(self)
        return d

# ------------------------------------------------------------------------------------------------------
# Cache
#
# In-memory, process-local (ingestion runs as a single instance). Re-fetches the sha via
# fetch_file_meta (cheap - one GitHub API call, no content download) once GITHUB_CACHE_TTL_SECONDS
# has elapsed; only re-downloads and re-parses the full page when that sha actually changed.
# On a fetch failure, serves the last good parse with stale=True rather than erroring, since a
# transient GitHub hiccup shouldn't take the hero section down.

_lock = threading.Lock()
_cache: dict = {"result": None, "sha": None, "fetched_at": 0.0}


def _parse(html: str) -> HeaderFetchResult:
    soup = BeautifulSoup(html, "html.parser")

    hero = soup.select_one(".hero") or soup

    name_el = hero.select_one("h1") or soup.select_one(".brand-name")
    name = name_el.get_text(strip=True) if name_el else ""

    eyebrow_el = hero.select_one(".hero-eyebrow")
    eyebrow = eyebrow_el.get_text(strip=True) if eyebrow_el else ""

    role_el = hero.select_one(".hero-sub")
    role = role_el.get_text(strip=True) if role_el else ""

    photo_el = hero.select_one(".hero-photo, img")
    photo_url = urljoin(PORTFOLIO_WEBSITE_URL, photo_el["src"]) if photo_el and photo_el.get("src") else None

    ctas = [
        Cta(label=a.get_text(strip=True), href=urljoin(PORTFOLIO_WEBSITE_URL, a["href"]))
        for a in hero.select(".cta a[href]")
        if a.get_text(strip=True)
    ]

    # Project counts are read from the actual <article class="item"> elements, NOT the
    # static placeholder text in #projCount - that number is only correct after the page's
    # own JS recomputes it client-side on load, so the value baked into the raw HTML is
    # stale by design (confirmed against the live site: markup says 13, actual count is 11).
    items = soup.select("article.item")
    featured = soup.select("article.item.featured")
    stats = {"projects": len(items), "featured": len(featured)} if items else {}

    return HeaderFetchResult(
        name=name,
        eyebrow=eyebrow,
        role=role,
        photo_url=photo_url,
        ctas=ctas,
        stats=stats,
    )


def _source_url() -> str:
    return urljoin(
        f"https://github.com/{PORTFOLIO_WEBSITE_REPO}/blob/{PORTFOLIO_WEBSITE_BRANCH}/",
        PORTFOLIO_WEBSITE_INDEX_PATH,
    )


def fetch_portfolio_header(force: bool = False) -> HeaderFetchResult:
    """Return the current hero data, re-scraping if the cache is stale (or force=True).

    Raises only when there is no cached result to fall back on AND the fetch itself fails -
    callers (main.py) turn that into a 502. Any other failure mode returns the last good
    parse with stale=True.
    """
    with _lock:
        cached: HeaderFetchResult | None = _cache["result"]
        age = time.time() - _cache["fetched_at"]

        if cached and not force and age < GITHUB_CACHE_TTL_SECONDS:
            return cached

        try:
            meta = fetch_file_meta(PORTFOLIO_WEBSITE_REPO, PORTFOLIO_WEBSITE_INDEX_PATH, PORTFOLIO_WEBSITE_BRANCH)
        except Exception:
            if cached:
                cached.stale = True
                return cached
            raise

        # Unchanged content: just refresh the TTL clock rather than re-downloading/re-parsing.
        if cached and not force and meta["sha"] == _cache["sha"]:
            _cache["fetched_at"] = time.time()
            cached.fetched_at = datetime.now(timezone.utc).isoformat()
            cached.stale = False
            return cached

        try:
            html = fetch_text(meta["download_url"])
            result = _parse(html)
        except Exception:
            if cached:
                cached.stale = True
                return cached
            raise

        result.source_url = _source_url()
        result.fetched_at = datetime.now(timezone.utc).isoformat()
        result.stale = False

        _cache["result"] = result
        _cache["sha"] = meta["sha"]
        _cache["fetched_at"] = time.time()

        return result

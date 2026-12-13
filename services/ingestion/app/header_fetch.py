# ------------------------------------------------------------------------------------------------------
# Script Name: header_fetch.py
# Description: Scrapes name/role/photo/CTAs/stats from the portfolio website's index.html. The
# result feeds both the frontend hero section and (as plain text) the retrieval index.
# Returns structured data, NOT raw HTML/CSS - the scraped markup is styled for a different page.
# ------------------------------------------------------------------------------------------------------

import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .config import Settings
from .github_client import GitHubClient


@dataclass
class Cta:
    label: str
    href: str


@dataclass
class HeaderFetchResult:
    name: str
    eyebrow: str          # e.g. "Bloomberg" - the .hero-eyebrow line
    role: str             # e.g. "Data Engineer & C++ Software Engineer | Bloomberg | ..."
    photo_url: str | None
    ctas: list[Cta] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)   # {"projects": 11, "featured": 4}
    source_url: str = ""
    fetched_at: str = ""
    stale: bool = False

    def as_dict(self) -> dict:
        return asdict(self)

    def to_text(self) -> str:
        """Plain-text rendering used as an indexable document."""
        lines = [f"Portfolio overview: {self.name}".strip()]
        if self.eyebrow:
            lines.append(f"Currently: {self.eyebrow}")
        if self.role:
            lines.append(f"Role: {self.role}")
        if self.stats.get("projects"):
            featured = self.stats.get("featured")
            lines.append(
                f"The portfolio website lists {self.stats['projects']} projects"
                + (f", {featured} of them featured." if featured else ".")
            )
        if self.ctas:
            lines.append("Links: " + "; ".join(f"{c.label} ({c.href})" for c in self.ctas))
        return "\n".join(lines)


class HeaderParser:
    def __init__(self, base_url: str):
        self.base_url = base_url

    def parse(self, html: str) -> HeaderFetchResult:
        soup = BeautifulSoup(html, "html.parser")
        hero = soup.select_one(".hero") or soup

        def text_of(scope, selector) -> str:
            el = scope.select_one(selector)
            return el.get_text(strip=True) if el else ""

        name_el = hero.select_one("h1") or soup.select_one(".brand-name")
        photo_el = hero.select_one(".hero-photo, img")

        ctas = [
            Cta(label=a.get_text(strip=True), href=urljoin(self.base_url, a["href"]))
            for a in hero.select(".cta a[href]")
            if a.get_text(strip=True)
        ]

        # Project counts come from the actual <article class="item"> elements, NOT the static
        # placeholder in #projCount - that is only correct after the page's own JS recomputes it.
        items = soup.select("article.item")
        stats = {"projects": len(items), "featured": len(soup.select("article.item.featured"))} if items else {}

        return HeaderFetchResult(
            name=name_el.get_text(strip=True) if name_el else "",
            eyebrow=text_of(hero, ".hero-eyebrow"),
            role=text_of(hero, ".hero-sub"),
            photo_url=urljoin(self.base_url, photo_el["src"]) if photo_el and photo_el.get("src") else None,
            ctas=ctas,
            stats=stats,
        )


class HeaderScraper:
    """Cached header scrape. The cache is in-memory and process-local (ingestion runs as one
    instance). After the TTL it re-checks only the blob sha (one cheap API call) and re-parses
    only if that changed. On failure it serves the last good parse with stale=True, since a
    transient GitHub hiccup shouldn't take the hero section down.
    """

    def __init__(self, github: GitHubClient, settings: Settings, parser: HeaderParser | None = None):
        self.github = github
        self.settings = settings
        self.parser = parser or HeaderParser(settings.website_url)
        self._lock = threading.Lock()
        self._result: HeaderFetchResult | None = None
        self._sha: str | None = None
        self._checked_at = 0.0

    @property
    def source_url(self) -> str:
        s = self.settings
        return urljoin(f"https://github.com/{s.website_repo}/blob/{s.website_branch}/", s.website_index_path)

    def parse(self, html: str) -> HeaderFetchResult:
        return self.parser.parse(html)

    def fetch(self, force: bool = False) -> HeaderFetchResult:
        """Raises only when there is no cached result to fall back on AND the fetch fails."""
        s = self.settings
        with self._lock:
            cached = self._result
            fresh = cached and not force and (time.time() - self._checked_at) < s.header_cache_ttl_seconds
            if fresh:
                return cached

            try:
                meta = self.github.file_meta(s.website_repo, s.website_index_path, s.website_branch)

                if cached and not force and meta["sha"] == self._sha:
                    self._checked_at = time.time()
                    cached.fetched_at = datetime.now(timezone.utc).isoformat()
                    cached.stale = False
                    return cached

                result = self.parse(self.github.download_text(meta["download_url"]))
            except Exception:
                if cached:
                    cached.stale = True
                    return cached
                raise

            result.source_url = self.source_url
            result.fetched_at = datetime.now(timezone.utc).isoformat()
            self._result, self._sha, self._checked_at = result, meta["sha"], time.time()
            return result

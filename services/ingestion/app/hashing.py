# ------------------------------------------------------------------------------------------------------
# Script Name: hashing.py
# Description: Builds the source manifest (what we would ingest, and the git blob sha of each
# item) and derives a single corpus hash from it. The hash lets /ingest/rebuild skip work when
# nothing upstream has changed, and the manifest is what /sources returns.
# ------------------------------------------------------------------------------------------------------
# Configuration

import hashlib
from dataclasses import dataclass, field, asdict

from .config import (
    CHUNKING_VERSION,
    EMBED_MODEL_NAME,
    GITHUB_REPOS,
    PORTFOLIO_ATTACHMENTS_PATH,
    PORTFOLIO_WEBSITE_BRANCH,
    PORTFOLIO_WEBSITE_INDEX_PATH,
    PORTFOLIO_WEBSITE_REPO,
)
from .github_client import fetch_file_meta, fetch_readme_meta, list_attachments

# source_type values, kept in one place so Chunk.source_type and the manifest agree
SOURCE_ATTACHMENT = "github_attachment"
SOURCE_README = "github_readme"
SOURCE_HEADER = "portfolio_header"

# ------------------------------------------------------------------------------------------------------
# Types

@dataclass
class SourceRef:
    """One ingestable upstream item, resolved to a blob sha so we can detect change
    without downloading it. `indexed` is False for sources that feed the UI rather
    than the retrieval corpus (currently just the portfolio header).
    """
    source_type: str
    source_id: str              # stable identity: "owner/repo" for a README, repo path for a file
    name: str                   # display/filename, e.g. "CV.pdf" or "README.md"
    sha: str | None = None      # git blob sha; None when the lookup failed
    download_url: str | None = None
    href: str | None = None     # human-facing link, surfaced in the UI sources list
    size: int | None = None
    indexed: bool = True
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class SourceManifest:
    sources: list[SourceRef] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def indexable(self) -> list[SourceRef]:
        return [s for s in self.sources if s.indexed and s.error is None and s.download_url]

# ------------------------------------------------------------------------------------------------------
# Functions

def _blob_href(repo: str, branch: str, path: str) -> str:
    return f"https://github.com/{repo}/blob/{branch}/{path}"


def _collect_attachments() -> tuple[list[SourceRef], list[str]]:
    """Files in the portfolio website repo's attachments directory (CV, dissertation, reports)."""
    try:
        items = list_attachments()
    except Exception as e:
        return [], [f"attachments listing failed ({PORTFOLIO_WEBSITE_REPO}/{PORTFOLIO_ATTACHMENTS_PATH}): {e}"]

    refs = [
        SourceRef(
            source_type=SOURCE_ATTACHMENT,
            source_id=item["path"],
            name=item["name"],
            sha=item["sha"],
            download_url=item["download_url"],
            href=_blob_href(PORTFOLIO_WEBSITE_REPO, PORTFOLIO_WEBSITE_BRANCH, item["path"]),
            size=item.get("size"),
        )
        for item in items
    ]

    return refs, []


def _collect_readmes() -> tuple[list[SourceRef], list[str]]:
    """The README of each project repo listed in GITHUB_REPOS."""
    refs, errors = [], []

    for repo in GITHUB_REPOS:
        try:
            meta = fetch_readme_meta(repo)
        except Exception as e:
            # Record the failure rather than dropping the repo silently: a transient
            # 404/403 should be visible in /sources and /ingest/status.
            errors.append(f"README fetch failed ({repo}): {e}")
            refs.append(
                SourceRef(
                    source_type=SOURCE_README,
                    source_id=repo,
                    name="README.md",
                    href=f"https://github.com/{repo}",
                    error=str(e),
                )
            )
            continue

        refs.append(
            SourceRef(
                source_type=SOURCE_README,
                source_id=repo,
                name=meta["name"],
                sha=meta["sha"],
                download_url=meta["download_url"],
                href=f"https://github.com/{repo}",
            )
        )

    return refs, errors


def _collect_header() -> tuple[list[SourceRef], list[str]]:
    """The portfolio website's index.html. Tracked for visibility in /sources, but not
    yet part of the retrieval corpus - header_fetch.py is still unimplemented, so it is
    marked indexed=False and excluded from the corpus hash.
    TODO: once header_fetch lands, set indexed=True so bio/stats text joins the index.
    """
    try:
        meta = fetch_file_meta(
            PORTFOLIO_WEBSITE_REPO, PORTFOLIO_WEBSITE_INDEX_PATH, PORTFOLIO_WEBSITE_BRANCH
        )
    except Exception as e:
        return [
            SourceRef(
                source_type=SOURCE_HEADER,
                source_id=PORTFOLIO_WEBSITE_INDEX_PATH,
                name=PORTFOLIO_WEBSITE_INDEX_PATH,
                indexed=False,
                error=str(e),
            )
        ], [f"header fetch failed ({PORTFOLIO_WEBSITE_REPO}/{PORTFOLIO_WEBSITE_INDEX_PATH}): {e}"]

    return [
        SourceRef(
            source_type=SOURCE_HEADER,
            source_id=meta["path"],
            name=PORTFOLIO_WEBSITE_INDEX_PATH,
            sha=meta["sha"],
            download_url=meta["download_url"],
            href=_blob_href(PORTFOLIO_WEBSITE_REPO, PORTFOLIO_WEBSITE_BRANCH, meta["path"]),
            indexed=False,
        )
    ], []


def collect_source_manifest() -> SourceManifest:
    """Resolve every upstream source to a blob sha. This is the only place that decides
    *what* gets ingested; both the corpus hash and the actual chunk loading work off the
    manifest it returns, so neither can drift from the other.
    """
    manifest = SourceManifest()

    for collect in (_collect_attachments, _collect_readmes, _collect_header):
        refs, errors = collect()
        manifest.sources.extend(refs)
        manifest.errors.extend(errors)

    # deterministic ordering so the corpus hash is stable across runs
    manifest.sources.sort(key=lambda s: (s.source_type, s.source_id))

    return manifest


def compute_corpus_hash(manifest: SourceManifest) -> str:
    """sha256 over the indexable sources' blob shas plus the knobs that change chunk
    content or embedding geometry. Bumping CHUNKING_VERSION or switching EMBED_MODEL_NAME
    therefore forces a rebuild even when every upstream sha is unchanged.
    """
    parts = [f"chunking:{CHUNKING_VERSION}", f"embed:{EMBED_MODEL_NAME}"]

    for source in manifest.indexable():
        parts.append(f"{source.source_type}:{source.source_id}:{source.sha}")

    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

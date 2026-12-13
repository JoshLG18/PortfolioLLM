# ------------------------------------------------------------------------------------------------------
# Script Name: manifest.py
# Description: Resolves every upstream source to a git blob sha (the SourceManifest), and derives
# a corpus hash from it. The hash lets a rebuild skip work when nothing upstream changed.
# ------------------------------------------------------------------------------------------------------

import hashlib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

from .config import Settings
from .github_client import GitHubClient

# source_type values, kept in one place so Chunk.source_type and the manifest agree
SOURCE_ATTACHMENT = "github_attachment"
SOURCE_README = "github_readme"
SOURCE_HEADER = "portfolio_header"


@dataclass
class SourceRef:
    """One ingestable upstream item, resolved to a blob sha so change is detectable without
    downloading it.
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
# Collectors - one per kind of upstream source

class SourceCollector(ABC):
    def __init__(self, github: GitHubClient, settings: Settings):
        self.github = github
        self.settings = settings

    @abstractmethod
    def collect(self) -> tuple[list[SourceRef], list[str]]:
        """Return (source refs, error messages). Must not raise: failures are data."""

    def _website_blob_href(self, path: str) -> str:
        s = self.settings
        return f"https://github.com/{s.website_repo}/blob/{s.website_branch}/{path}"


class AttachmentCollector(SourceCollector):
    """Files in the portfolio website repo's attachments directory (CV, dissertation, reports)."""

    def collect(self):
        s = self.settings
        try:
            items = self.github.list_attachments()
        except Exception as e:
            return [], [f"attachments listing failed ({s.website_repo}/{s.attachments_path}): {e}"]

        return [
            SourceRef(
                source_type=SOURCE_ATTACHMENT,
                source_id=item["path"],
                name=item["name"],
                sha=item["sha"],
                download_url=item["download_url"],
                href=self._website_blob_href(item["path"]),
                size=item.get("size"),
            )
            for item in items
        ], []


class ReadmeCollector(SourceCollector):
    """The README of each project repo listed in GITHUB_REPOS."""

    def collect(self):
        refs, errors = [], []

        for repo in self.settings.github_repos:
            href = f"https://github.com/{repo}"
            try:
                meta = self.github.readme_meta(repo)
            except Exception as e:
                # Record the failure rather than dropping the repo silently: a transient
                # 404/403 should be visible in /sources and /ingest/status.
                errors.append(f"README fetch failed ({repo}): {e}")
                refs.append(
                    SourceRef(SOURCE_README, source_id=repo, name="README.md", href=href, error=str(e))
                )
                continue

            refs.append(
                SourceRef(
                    SOURCE_README,
                    source_id=repo,
                    name=meta["name"],
                    sha=meta["sha"],
                    download_url=meta["download_url"],
                    href=href,
                )
            )

        return refs, errors


class HeaderCollector(SourceCollector):
    """The portfolio website's index.html. Its hero text (name, role, stats, links) is indexed
    so questions about the bio/portfolio overview can be answered.
    """

    def collect(self):
        s = self.settings
        try:
            meta = self.github.file_meta(s.website_repo, s.website_index_path, s.website_branch)
        except Exception as e:
            return [
                SourceRef(
                    SOURCE_HEADER,
                    source_id=s.website_index_path,
                    name=s.website_index_path,
                    error=str(e),
                )
            ], [f"header fetch failed ({s.website_repo}/{s.website_index_path}): {e}"]

        return [
            SourceRef(
                SOURCE_HEADER,
                source_id=meta["path"],
                name=s.website_index_path,
                sha=meta["sha"],
                download_url=meta["download_url"],
                href=self._website_blob_href(meta["path"]),
            )
        ], []


class ManifestBuilder:
    """The only place that decides *what* gets ingested; both the corpus hash and the chunk
    loading work off the manifest it returns, so neither can drift from the other.
    """

    def __init__(self, collectors: list[SourceCollector]):
        self.collectors = collectors

    @classmethod
    def default(cls, github: GitHubClient, settings: Settings) -> "ManifestBuilder":
        return cls([
            AttachmentCollector(github, settings),
            ReadmeCollector(github, settings),
            HeaderCollector(github, settings),
        ])

    def build(self) -> SourceManifest:
        manifest = SourceManifest()

        for collector in self.collectors:
            refs, errors = collector.collect()
            manifest.sources.extend(refs)
            manifest.errors.extend(errors)

        # deterministic ordering so the corpus hash is stable across runs
        manifest.sources.sort(key=lambda s: (s.source_type, s.source_id))
        return manifest


class CorpusHasher:
    """sha256 over the indexable sources' blob shas plus the knobs that change chunk content or
    embedding geometry, so bumping chunking_version or switching embed model forces a rebuild.
    """

    def __init__(self, settings: Settings):
        self.settings = settings

    def hash(self, manifest: SourceManifest) -> str:
        parts = [f"chunking:{self.settings.chunking_version}", f"embed:{self.settings.embed_model_name}"]
        parts += [f"{s.source_type}:{s.source_id}:{s.sha}" for s in manifest.indexable()]
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

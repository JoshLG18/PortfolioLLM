# ------------------------------------------------------------------------------------------------------
# Script Name: loader.py
# Description: Turns the resolved source manifest into Chunks. File downloads are cached on disk
# keyed by git blob sha, so a rebuild only re-downloads what actually changed upstream.
# ------------------------------------------------------------------------------------------------------

import os
from abc import ABC, abstractmethod

from .chunking import Chunk, DocumentChunker, slugify
from .config import Settings
from .extractors import ExtractorRegistry
from .github_client import GitHubClient
from .header_fetch import HeaderScraper
from .manifest import SOURCE_HEADER, SOURCE_README, SourceManifest, SourceRef


class SourceCache:
    """On-disk cache of downloaded files. A git blob sha is content-addressed, so a sidecar
    recording the same sha means the bytes on disk are exactly the bytes upstream.
    """

    def __init__(self, directory: str, github: GitHubClient):
        self.directory = directory
        self.github = github

    def _name(self, source: SourceRef) -> str:
        # The extension must survive: the extractor registry dispatches on it.
        if source.source_type == SOURCE_README:
            # namespace by repo so two repos' README.md do not collide
            return f"{slugify(source.source_id)}__{source.name}"
        stem, ext = os.path.splitext(source.name)
        return f"{slugify(stem)}{ext.lower()}"

    def _is_valid(self, path: str, sha_path: str, sha: str | None) -> bool:
        if not sha or not os.path.exists(path) or not os.path.exists(sha_path):
            return False
        try:
            with open(sha_path) as f:
                return f.read().strip() == sha
        except OSError:
            return False

    def ensure(self, source: SourceRef) -> str:
        """Local path holding this source's bytes, downloading only on a cache miss."""
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, self._name(source))
        sha_path = path + ".sha"

        if self._is_valid(path, sha_path, source.sha):
            return path

        content = self.github.download_bytes(source.download_url)

        # payload first, sidecar second: a crash in between reads as invalid, never as stale-but-current
        with open(path, "wb") as f:
            f.write(content)
        with open(sha_path, "w") as f:
            f.write(source.sha or "")

        return path


class DocumentLoader(ABC):
    """Strategy: knows how to turn one kind of SourceRef into Chunks."""

    @abstractmethod
    def supports(self, source: SourceRef) -> bool: ...

    @abstractmethod
    def load(self, source: SourceRef) -> list[Chunk]: ...

    @staticmethod
    def title_for(source: SourceRef) -> str:
        if source.source_type == SOURCE_README:
            return f"{source.source_id.split('/')[-1]} (README)"  # "JoshLG18/Dissertation" -> "Dissertation (README)"
        return os.path.splitext(source.name)[0]                    # "CV.pdf" -> "CV"


class FileDocumentLoader(DocumentLoader):
    """READMEs and attachments: download (cached), extract, chunk."""

    def __init__(self, cache: SourceCache, extractors: ExtractorRegistry, chunker: DocumentChunker):
        self.cache = cache
        self.extractors = extractors
        self.chunker = chunker

    def supports(self, source: SourceRef) -> bool:
        # attachments legitimately include non-documents (profile.jpeg); those are skipped
        return source.source_type != SOURCE_HEADER and self.extractors.supports(source.name)

    def load(self, source: SourceRef) -> list[Chunk]:
        return self.chunker.from_file(
            self.cache.ensure(source),
            source_type=source.source_type,
            source_id=source.source_id,
            title=self.title_for(source),
            href=source.href,
        )


class HeaderDocumentLoader(DocumentLoader):
    """The portfolio site's hero, rendered as a short plain-text overview document."""

    def __init__(self, github: GitHubClient, scraper: HeaderScraper, chunker: DocumentChunker):
        self.github = github
        self.scraper = scraper
        self.chunker = chunker

    def supports(self, source: SourceRef) -> bool:
        return source.source_type == SOURCE_HEADER

    def load(self, source: SourceRef) -> list[Chunk]:
        text = self.scraper.parse(self.github.download_text(source.download_url)).to_text()
        return self.chunker.from_text(text, source.source_type, source.source_id, "Portfolio overview", source.href)


class ChunkLoader:
    def __init__(self, loaders: list[DocumentLoader]):
        self.loaders = loaders

    @classmethod
    def default(cls, github: GitHubClient, settings: Settings, scraper: HeaderScraper | None = None) -> "ChunkLoader":
        from .chunking import StructuredChunker

        extractors = ExtractorRegistry()
        chunker = DocumentChunker(extractors, StructuredChunker(settings))
        scraper = scraper or HeaderScraper(github, settings)
        return cls([
            FileDocumentLoader(SourceCache(settings.github_cache_dir, github), extractors, chunker),
            HeaderDocumentLoader(github, scraper, chunker),
        ])

    def load(self, manifest: SourceManifest) -> tuple[list[Chunk], list[str]]:
        """Returns (chunks, errors). One unparseable document is recorded as an error and
        skipped rather than failing the whole rebuild.
        """
        chunks: list[Chunk] = []
        errors: list[str] = []

        for source in manifest.indexable():
            loader = next((l for l in self.loaders if l.supports(source)), None)
            if loader is None:
                continue

            try:
                produced = loader.load(source)
            except Exception as e:
                errors.append(f"{source.source_type} {source.source_id}: {e}")
                continue

            if not produced:
                errors.append(f"{source.source_type} {source.source_id}: produced no chunks (empty or too short)")
                continue

            chunks.extend(produced)

        return chunks, errors

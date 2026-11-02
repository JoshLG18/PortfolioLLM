# ------------------------------------------------------------------------------------------------------
# Script Name: github_docs.py
# Description: Turns the resolved source manifest into Chunks. Downloads are cached on disk and
# keyed by git blob sha, so a rebuild only re-downloads what actually changed upstream.
# ------------------------------------------------------------------------------------------------------
# Configuration

import os

from .chunking import Chunk, file_to_chunks, slugify
from .config import GITHUB_CACHE_DIR
from .extractors import EXTRACTORS
from .github_client import fetch_attachment
from .hashing import SOURCE_ATTACHMENT, SOURCE_README, SourceManifest, SourceRef

# ------------------------------------------------------------------------------------------------------
# Cache

def _cache_name(source: SourceRef) -> str:
    """Cache filename for a source. The extension must survive, because file_to_chunks
    dispatches on it to pick an extractor.
    """
    ext = os.path.splitext(source.name)[1].lower()

    if source.source_type == SOURCE_README:
        # namespace by repo so two repos' README.md do not collide in the cache
        return f"{slugify(source.source_id)}__{source.name}"

    return f"{slugify(os.path.splitext(source.name)[0])}{ext}"


def _cached_path(source: SourceRef) -> tuple[str, str]:
    cache_path = os.path.join(GITHUB_CACHE_DIR, _cache_name(source))
    return cache_path, cache_path + ".sha"


def _is_cache_valid(cache_path: str, sha_path: str, sha: str | None) -> bool:
    """Valid iff the payload exists and the sidecar records the same blob sha we just
    resolved from the API. A git blob sha is content-addressed, so matching shas mean
    the bytes on disk are exactly the bytes upstream - no TTL guesswork needed.
    """
    if not sha or not os.path.exists(cache_path) or not os.path.exists(sha_path):
        return False

    try:
        with open(sha_path) as f:
            return f.read().strip() == sha
    except OSError:
        return False


def _ensure_cached(source: SourceRef) -> str:
    """Return a local path holding this source's bytes, downloading only on a cache miss."""
    cache_path, sha_path = _cached_path(source)

    if _is_cache_valid(cache_path, sha_path, source.sha):
        return cache_path

    content = fetch_attachment(source.download_url) # raw bytes; works for both PDFs and markdown

    # write payload first, then the sha sidecar - if we crash between the two, the cache
    # simply reads as invalid next time rather than claiming stale bytes are current
    with open(cache_path, "wb") as f:
        f.write(content)

    with open(sha_path, "w") as f:
        f.write(source.sha or "")

    return cache_path

# ------------------------------------------------------------------------------------------------------
# Labelling

def _display_title(source: SourceRef) -> str:
    if source.source_type == SOURCE_README:
        project = source.source_id.split("/")[-1] # "JoshLG18/Dissertation" -> "Dissertation"
        return f"{project} (README)"

    return os.path.splitext(source.name)[0] # "CV.pdf" -> "CV"

# ------------------------------------------------------------------------------------------------------
# Loading

def load_chunks_from_manifest(manifest: SourceManifest) -> tuple[list[Chunk], list[str]]:
    """Chunk every indexable source in the manifest.

    Returns (chunks, errors). A single unparseable document is recorded as an error and
    skipped rather than failing the whole rebuild - one malformed PDF should not take the
    index down.
    """
    os.makedirs(GITHUB_CACHE_DIR, exist_ok=True)

    chunks: list[Chunk] = []
    errors: list[str] = []

    for source in manifest.indexable():
        ext = os.path.splitext(source.name)[1].lower()

        if ext not in EXTRACTORS:
            # attachments legitimately include non-documents (profile.jpeg); not an error
            continue

        try:
            cache_path = _ensure_cached(source)

            source_chunks = file_to_chunks(
                cache_path,
                source_type=source.source_type,
                source_id=source.source_id,
                title=_display_title(source),
                href=source.href,
            )
        except Exception as e:
            errors.append(f"{source.source_type} {source.source_id}: {e}")
            continue

        if not source_chunks:
            errors.append(f"{source.source_type} {source.source_id}: produced no chunks (empty or too short)")
            continue

        chunks.extend(source_chunks)

    return chunks, errors


# ------------------------------------------------------------------------------------------------------
# Backwards-compatible wrappers
#
# The manifest-driven path above is the one /ingest/rebuild uses: it resolves shas once and
# reuses them for both the corpus hash and the download cache. These two helpers keep the
# original entry points working for ad-hoc use.

def load_attachment_chunks() -> list[Chunk]:
    from .hashing import collect_source_manifest

    manifest = collect_source_manifest()
    manifest.sources = [s for s in manifest.sources if s.source_type == SOURCE_ATTACHMENT]

    return load_chunks_from_manifest(manifest)[0]


def load_readme_chunks() -> list[Chunk]:
    from .hashing import collect_source_manifest

    manifest = collect_source_manifest()
    manifest.sources = [s for s in manifest.sources if s.source_type == SOURCE_README]

    return load_chunks_from_manifest(manifest)[0]

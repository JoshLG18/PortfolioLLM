# ------------------------------------------------------------------------------------------------------
# Script Name: chunking.py
# Description: Chunk data type plus chunkers. WordChunker is a fixed sliding window;
# StructuredChunker respects headings, paragraphs and sentences; DocumentChunker turns a file
# (or raw text) into labelled Chunk objects.
# ------------------------------------------------------------------------------------------------------

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .extractors import ExtractorRegistry


@dataclass
class Chunk:
    chunk_id: str
    source_type: str  # "github_attachment" | "github_readme" | "portfolio_header"
    source_id: str
    title: str
    text: str
    section_path: str | None
    token_count: int
    href: str | None = None


def slugify(value: str) -> str:
    """Stable, filesystem/URL-safe identifier used to build chunk_ids."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


class Chunker(ABC):
    def __init__(self, settings: Settings):
        self.chunk_words = settings.chunk_words
        self.overlap_words = settings.chunk_overlap_words
        self.min_chars = settings.min_chars

    @abstractmethod
    def chunk(self, text: str) -> list[str]: ...


class WordChunker(Chunker):
    """Fixed-size sliding window over whitespace-separated words."""

    def chunk(self, text: str) -> list[str]:
        words = text.split()

        if len(words) <= self.chunk_words:
            return [text] if len(text) >= self.min_chars else []

        chunks, step = [], self.chunk_words - self.overlap_words

        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + self.chunk_words])
            if len(piece) >= self.min_chars:
                chunks.append(piece)
            if start + self.chunk_words >= len(words):
                break

        return chunks


@dataclass
class _Section:
    heading: str
    paragraphs: list[str]


class StructuredChunker(Chunker):
    """Heading/section-aware chunking with sentence-aware packing.

    Sections (split on Markdown headings, ignoring '#' lines inside code fences) are packed
    paragraph by paragraph up to chunk_words; oversized paragraphs fall back to sentences, then
    words. Trailing units carry over as overlap, each chunk is prefixed with its heading, and
    chunks too short to stand alone are merged into a neighbour rather than dropped.
    """

    HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")
    SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, settings: Settings, fallback: Chunker | None = None):
        super().__init__(settings)
        self.fallback = fallback or WordChunker(settings)

    def chunk(self, text: str) -> list[str]:
        pieces: list[str] = []
        for section in self._split_sections(text):
            pieces.extend(self._pack(section))

        chunks = self._merge_small(pieces)
        return chunks or self.fallback.chunk(text)

    # -- sectioning

    def _split_sections(self, text: str) -> list[_Section]:
        sections: list[_Section] = []
        heading, paragraphs, buffer = "", [], []
        in_fence = False

        def flush_paragraph():
            if buffer:
                paragraphs.append(" ".join(buffer).strip())
                buffer.clear()

        for line in text.splitlines():
            if line.lstrip().startswith("```"):
                in_fence = not in_fence

            match = None if in_fence else self.HEADING_RE.match(line)

            if match:
                flush_paragraph()
                if paragraphs:
                    sections.append(_Section(heading, paragraphs[:]))
                    paragraphs.clear()
                heading = match.group(1).strip()
            elif not line.strip():
                flush_paragraph()
            else:
                buffer.append(line.strip())

        flush_paragraph()
        if paragraphs:
            sections.append(_Section(heading, paragraphs))

        return sections

    # -- packing

    def _units(self, paragraphs: list[str]) -> list[str]:
        units: list[str] = []
        for paragraph in paragraphs:
            if len(paragraph.split()) <= self.chunk_words:
                units.append(paragraph)
            else:
                units.extend(s for s in self.SENTENCE_RE.split(paragraph) if s)

        bounded: list[str] = []
        for unit in units:  # a single "sentence" can still exceed the limit (e.g. extracted tables)
            words = unit.split()
            bounded.extend(
                " ".join(words[i:i + self.chunk_words]) for i in range(0, len(words), self.chunk_words)
            )
        return bounded

    def _overlap_tail(self, units: list[str]) -> tuple[list[str], int]:
        keep, kept_words = [], 0
        for previous in reversed(units):
            n = len(previous.split())
            if kept_words + n > self.overlap_words:
                break
            keep.insert(0, previous)
            kept_words += n
        return keep, kept_words

    def _pack(self, section: _Section) -> list[str]:
        prefix = f"{section.heading}\n" if section.heading else ""
        out: list[str] = []
        current: list[str] = []
        count = 0

        for unit in self._units(section.paragraphs):
            n = len(unit.split())
            if current and count + n > self.chunk_words:
                out.append(prefix + "\n".join(current))
                current, count = self._overlap_tail(current)
            current.append(unit)
            count += n

        if current:
            out.append(prefix + "\n".join(current))

        return out

    def _merge_small(self, pieces: list[str]) -> list[str]:
        """Fold too-short pieces into the following piece (or the previous one at the end)."""
        merged: list[str] = []
        carry = ""

        for piece in pieces:
            piece = f"{carry}\n{piece}" if carry else piece
            carry = ""
            if len(piece) < self.min_chars:
                carry = piece
            else:
                merged.append(piece)

        if carry:
            if merged:
                merged[-1] = f"{merged[-1]}\n{carry}"
            elif len(carry) >= self.min_chars:
                merged.append(carry)

        return merged


class DocumentChunker:
    """Extracts, chunks and labels one document as Chunk objects."""

    def __init__(self, extractors: ExtractorRegistry, chunker: Chunker):
        self.extractors = extractors
        self.chunker = chunker

    def from_text(
        self,
        text: str,
        source_type: str,
        source_id: str,
        title: str,
        href: str | None = None,
    ) -> list[Chunk]:
        id_prefix = slugify(source_id)

        return [
            Chunk(
                chunk_id=f"{id_prefix}__{i}",
                source_type=source_type,
                source_id=source_id,
                title=f"{title} — chunk {i + 1}",
                text=piece,
                section_path=None,
                token_count=len(piece.split()),
                href=href,
            )
            for i, piece in enumerate(self.chunker.chunk(text))
        ]

    def from_file(
        self,
        path: Path | str,
        source_type: str,
        source_id: str | None = None,
        title: str | None = None,
        href: str | None = None,
    ) -> list[Chunk]:
        """source_id/title/href default to the on-disk filename, but callers should pass the
        upstream identity: the cache path is an implementation detail, and the title and href
        are what the UI shows and links to.
        """
        base = os.path.basename(path)
        return self.from_text(
            self.extractors.extract(path),
            source_type,
            source_id or base,
            title or base,
            href,
        )

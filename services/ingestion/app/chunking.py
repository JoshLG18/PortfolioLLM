# ------------------------------------------------------------------------------------------------------
# Script Name: chunking.py
# Description: This script defines functions to chunk text into smaller segments based on word count and overlap
# ------------------------------------------------------------------------------------------------------

# Configuration
from dataclasses import dataclass
from pathlib import Path
import os
import re
from .extractors import EXTRACTORS
from .config import CHUNK_WORDS, CHUNK_OVERLAP_WORDS, MIN_CHARS

@dataclass
class Chunk:
    chunk_id: str
    source_type: str  # "local_doc" | "github_readme" | "portfolio_header"
    source_id: str
    title: str
    text: str
    section_path: str | None
    token_count: int
    href: str | None = None

# ------------------------------------------------------------------------------------------------------
# Functions

def chunk_text_words(text: str, chunk_words: int, overlap_words: int) -> list[str]:

    words = text.split() # split the input text into a list of words using whitespace as the delimiter

    if len(words) <= chunk_words: # if the number of words is less than or equal to the specified chunk size
        return [text] if len(text) >= MIN_CHARS else [] # return the entire text as a single chunk
    
    chunks, step = [], chunk_words - overlap_words # initialize an empty list to store the chunks and calculate the step size for overlapping chunks

    for start in range(0, len(words), step): # iterate through the words list in steps of the calculated step size
        chunk = " ".join(words[start:start + chunk_words])

        if len(chunk) >= MIN_CHARS: # if the length of the current chunk is greater than or equal to the specified minimum character count
            chunks.append(chunk) # join the words in the current chunk and append it to the chunks list

        if start + chunk_words >= len(words): # if the end index of the current chunk exceeds the length of the words list
            break # exit the loop to avoid creating an incomplete chunk

    return chunks # return the list of generated chunks


def chunk_structured(text: str, source_type: str) -> list[str]:
    """Heading/section-boundary chunking for Markdown/HTML-derived text, with sentence-aware
    paragraph merging for everything else (e.g. PDFs). Sections are packed up to CHUNK_WORDS;
    oversized paragraphs are split on sentence boundaries; the last sentence(s) of a chunk are
    carried over as overlap. Each chunk is prefixed with its nearest heading for context.
    """
    heading_re = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")
    sections: list[tuple[str, list[str]]] = []  # (heading, paragraphs)
    heading, paras, buf = "", [], []
    in_fence = False  # '#' lines inside ``` code blocks are comments, not headings

    def flush_para():
        if buf:
            paras.append(" ".join(buf).strip())
            buf.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else heading_re.match(line)
        if m:
            flush_para()
            if paras:
                sections.append((heading, paras[:]))
                paras.clear()
            heading = m.group(1).strip()
        elif not line.strip():
            flush_para()
        else:
            buf.append(line.strip())
    flush_para()
    if paras:
        sections.append((heading, paras))

    def units(paragraphs: list[str]) -> list[str]:
        out = []
        for p in paragraphs:
            if len(p.split()) <= CHUNK_WORDS:
                out.append(p)
            else:
                out.extend(s for s in re.split(r"(?<=[.!?])\s+", p) if s)
        final = []
        for u in out:  # a single "sentence" can still exceed the limit (e.g. extracted tables)
            ws = u.split()
            final.extend(" ".join(ws[i:i + CHUNK_WORDS]) for i in range(0, len(ws), CHUNK_WORDS))
        return final

    chunks: list[str] = []
    for head, paragraphs in sections:
        prefix = f"{head}\n" if head else ""
        cur: list[str] = []
        count = 0
        for u in units(paragraphs):
            w = len(u.split())
            if cur and count + w > CHUNK_WORDS:
                chunks.append(prefix + "\n".join(cur))
                keep, kc = [], 0
                for prev in reversed(cur):  # carry trailing units as overlap
                    pw = len(prev.split())
                    if kc + pw > CHUNK_OVERLAP_WORDS:
                        break
                    keep.insert(0, prev)
                    kc += pw
                cur, count = keep, kc
            cur.append(u)
            count += w
        if cur:
            chunks.append(prefix + "\n".join(cur))

    chunks = [c for c in chunks if len(c) >= MIN_CHARS]
    return chunks or chunk_text_words(text, CHUNK_WORDS, CHUNK_OVERLAP_WORDS)


def slugify(value: str) -> str:
    """Stable, filesystem/URL-safe identifier used to build chunk_ids."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def file_to_chunks(
    path: Path,
    source_type: str,
    source_id: str | None = None,
    title: str | None = None,
    href: str | None = None,
) -> list[Chunk]:
    """Extract, chunk and label one file.

    source_id/title/href default to the on-disk filename, but callers should pass the
    upstream identity instead: the cache path is an implementation detail, and the title
    and href are what the UI shows and links to. A README cached as
    "JoshLG18_Dissertation_README.md" should surface as source_id "JoshLG18/Dissertation"
    with an href pointing at the repo.
    """
    ext = os.path.splitext(path)[1].lower() # get the file extension of the input path and convert it to lowercase
    text = EXTRACTORS[ext](path) # use the appropriate extractor function from the EXTRACTORS dictionary to extract text from the file based on its extension
    base = os.path.basename(path) # get the base name of the file (i.e., the file name without the directory path)

    source_id = source_id or base
    display = title or base
    id_prefix = slugify(source_id)

    return [
        Chunk(
            chunk_id=f"{id_prefix}__{i}",
            source_type=source_type,
            source_id=source_id,
            title=f"{display} — chunk {i+1}",
            text=chunk,
            section_path=None,
            token_count=len(chunk.split()),
            href=href,
        )
        for i, chunk in enumerate(chunk_structured(text, source_type))
    ]
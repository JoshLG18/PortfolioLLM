# ------------------------------------------------------------------------------------------------------
# Script Name: extractors.py
# Description: TextExtractor implementations (PDF, HTML, Markdown) and a registry that picks one
# by file extension.
# ------------------------------------------------------------------------------------------------------

import os
from abc import ABC, abstractmethod
from pathlib import Path


class TextExtractor(ABC):
    extensions: tuple[str, ...] = ()

    @abstractmethod
    def extract(self, path: Path) -> str: ...


class PdfExtractor(TextExtractor):
    extensions = (".pdf",)

    def extract(self, path: Path) -> str:
        from pypdf import PdfReader

        with open(path, "rb") as f:
            return "\n\n".join(page.extract_text() or "" for page in PdfReader(f).pages)


class HtmlExtractor(TextExtractor):
    extensions = (".html", ".htm")

    def extract(self, path: Path) -> str:
        from bs4 import BeautifulSoup

        with open(path, encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")

        for tag in soup(["script", "style", "noscript"]):  # code, not content
            tag.decompose()

        return soup.get_text(separator="\n", strip=True)


class MarkdownExtractor(TextExtractor):
    extensions = (".md", ".markdown")

    def extract(self, path: Path) -> str:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()


class ExtractorRegistry:
    def __init__(self, extractors: list[TextExtractor] | None = None):
        extractors = extractors or [PdfExtractor(), HtmlExtractor(), MarkdownExtractor()]
        self._by_ext = {ext: e for e in extractors for ext in e.extensions}

    def supports(self, path: str | Path) -> bool:
        return os.path.splitext(path)[1].lower() in self._by_ext

    def extract(self, path: str | Path) -> str:
        ext = os.path.splitext(path)[1].lower()
        if ext not in self._by_ext:
            raise ValueError(f"no extractor for '{ext}' files")
        return self._by_ext[ext].extract(Path(path))

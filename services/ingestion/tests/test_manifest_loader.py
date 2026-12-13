from app.chunking import DocumentChunker, StructuredChunker
from app.config import Settings
from app.extractors import ExtractorRegistry
from app.header_fetch import HeaderParser, HeaderScraper
from app.loader import ChunkLoader, FileDocumentLoader, HeaderDocumentLoader, SourceCache
from app.manifest import (
    SOURCE_ATTACHMENT, SOURCE_HEADER, SOURCE_README, CorpusHasher, ManifestBuilder, SourceManifest, SourceRef,
)

S = Settings(github_repos=["o/good", "o/bad"], github_cache_dir="")
HTML = """<html><body><section class="hero"><p class="hero-eyebrow">Bloomberg</p><h1>Josh Le Grice</h1>
<p class="hero-sub">Data Engineer</p><img src="photo.jpg"><div class="cta"><a href="#projects">Projects</a></div></section>
<article class="item featured"></article><article class="item"></article></body></html>"""


class FakeGitHub:
    def __init__(self):
        self.downloads = 0

    def list_attachments(self):
        return [{"name": "CV.pdf", "path": "attachments/CV.pdf", "sha": "s1", "size": 1, "download_url": "u/cv"}]

    def readme_meta(self, repo):
        if repo == "o/bad":
            raise RuntimeError("404")
        return {"repo": repo, "name": "README.md", "sha": "s2", "download_url": "u/readme"}

    def file_meta(self, repo, path, ref):
        return {"path": path, "sha": "s3", "download_url": "u/index"}

    def download_bytes(self, url):
        self.downloads += 1
        return b"# Project\n" + b"A readme sentence that is definitely long enough. " * 5

    def download_text(self, url):
        return HTML


def manifest():
    return ManifestBuilder.default(FakeGitHub(), S).build()


def test_manifest_collects_all_sources_and_records_errors():
    m = manifest()
    types = [s.source_type for s in m.sources]
    assert types == sorted(types) and {SOURCE_ATTACHMENT, SOURCE_README, SOURCE_HEADER} == set(types)
    assert any("o/bad" in e for e in m.errors)
    assert all(s.source_id != "o/bad" for s in m.indexable())
    assert any(s.source_type == SOURCE_HEADER for s in m.indexable())  # header is now indexed


def test_corpus_hash_changes_with_sha_and_version():
    h = CorpusHasher(S)
    m = manifest()
    base = h.hash(m)
    assert base == h.hash(manifest())
    m.sources[0].sha = "changed"
    assert h.hash(m) != base
    assert CorpusHasher(Settings(github_repos=S.github_repos, chunking_version="vX")).hash(manifest()) != base


def test_header_parser_and_text():
    r = HeaderParser("https://x.io/").parse(HTML)
    assert r.name == "Josh Le Grice" and r.stats == {"projects": 2, "featured": 1}
    assert r.photo_url == "https://x.io/photo.jpg"
    text = r.to_text()
    assert "2 projects, 1 of them featured" in text and "Bloomberg" in text and "Projects" in text


def test_header_scraper_caches_and_serves_stale():
    gh = FakeGitHub()
    scraper = HeaderScraper(gh, Settings())
    first = scraper.fetch()
    assert scraper.fetch() is first                    # within TTL
    gh.file_meta = lambda *a: (_ for _ in ()).throw(RuntimeError("down"))
    stale = scraper.fetch(force=True)
    assert stale.stale is True and stale.name == "Josh Le Grice"


def test_source_cache_downloads_once(tmp_path):
    gh = FakeGitHub()
    cache = SourceCache(str(tmp_path), gh)
    src = SourceRef(SOURCE_README, "o/good", "README.md", sha="s2", download_url="u")
    p1, p2 = cache.ensure(src), cache.ensure(src)
    assert p1 == p2 and gh.downloads == 1
    src.sha = "new"
    cache.ensure(src)
    assert gh.downloads == 2


def test_chunk_loader_end_to_end_with_failures(tmp_path):
    settings = Settings(github_repos=["o/good"], github_cache_dir=str(tmp_path))
    gh = FakeGitHub()
    m = ManifestBuilder.default(gh, settings).build()
    # the attachment is a PDF: our fake returns markdown bytes, which the PDF extractor rejects
    chunks, errors = ChunkLoader.default(gh, settings).load(m)
    types = {c.source_type for c in chunks}
    assert types == {SOURCE_README, SOURCE_HEADER}
    assert any("github_attachment" in e for e in errors)
    header = next(c for c in chunks if c.source_type == SOURCE_HEADER)
    assert "Josh Le Grice" in header.text and header.title.startswith("Portfolio overview")
    readme = next(c for c in chunks if c.source_type == SOURCE_README)
    assert readme.title.startswith("good (README)")


def test_loader_skips_unsupported_extensions(tmp_path):
    gh = FakeGitHub()
    m = SourceManifest([SourceRef(SOURCE_ATTACHMENT, "a/profile.jpeg", "profile.jpeg", sha="x", download_url="u")])
    chunks, errors = ChunkLoader.default(gh, Settings(github_cache_dir=str(tmp_path))).load(m)
    assert chunks == [] and errors == []

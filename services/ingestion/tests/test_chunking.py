from app.chunking import DocumentChunker, StructuredChunker, WordChunker, slugify
from app.config import Settings
from app.extractors import ExtractorRegistry

S = Settings()
structured = StructuredChunker(S)


def words(c): return len(c.split())


def test_headings_split_sections_and_prefix():
    text = "# Alpha\n" + "alpha sentence here. " * 10 + "\n\n## Beta\n" + "beta sentence here. " * 10
    chunks = structured.chunk(text)
    assert len(chunks) == 2
    assert chunks[0].startswith("Alpha\n") and chunks[1].startswith("Beta\n")


def test_no_headings_single_chunk():
    assert len(structured.chunk("plain paragraph with enough characters to pass the minimum. " * 3)) == 1


def test_long_text_is_bounded_and_complete():
    chunks = structured.chunk("word " * 2000)
    assert all(words(c) <= S.chunk_words for c in chunks)
    assert sum(words(c) for c in chunks) >= 2000


def test_sentence_packing_has_overlap():
    text = " ".join(f"Sentence number {i} has a few words in it." for i in range(400))
    chunks = structured.chunk(text)
    assert len(chunks) > 1 and all(words(c) <= S.chunk_words for c in chunks)
    assert chunks[0].splitlines()[-1] in chunks[1].splitlines()


def test_tiny_and_empty_text_dropped():
    assert structured.chunk("hi") == []
    assert structured.chunk("") == []


def test_hash_in_code_fence_is_not_a_heading():
    text = "# Setup\nRun the following to install everything you need.\n```bash\n# install deps\nnpm install\n```\n"
    chunks = structured.chunk(text)
    assert len(chunks) == 1 and "# install deps" in chunks[0]


def test_small_section_merged_into_next_not_dropped():
    text = "# Licence\nMIT\n\n# Usage\n" + "Run the tool with the documented flags every time. " * 5
    chunks = structured.chunk(text)
    assert len(chunks) == 1 and "MIT" in chunks[0] and "Usage" in chunks[0]


def test_trailing_small_section_merged_into_previous():
    text = "# Usage\n" + "Run the tool with the documented flags every time. " * 5 + "\n\n# Licence\nMIT"
    chunks = structured.chunk(text)
    assert len(chunks) == 1 and chunks[0].rstrip().endswith("MIT")


def test_word_chunker_window_and_overlap():
    chunks = WordChunker(S).chunk("word " * 1000)
    assert [words(c) for c in chunks] == [800, 300]
    assert WordChunker(S).chunk("tiny") == []


def test_slugify():
    assert slugify("JoshLG18/Dissertation README") == "JoshLG18_Dissertation_README"


def test_document_chunker_from_file(tmp_path):
    f = tmp_path / "R.md"
    f.write_text("# Title\n" + "content line that is long enough. " * 8)
    dc = DocumentChunker(ExtractorRegistry(), structured)
    chunks = dc.from_file(f, "github_readme", source_id="a/b", title="b", href="http://x")
    assert chunks[0].chunk_id == "a_b__0"
    assert chunks[0].href == "http://x" and chunks[0].title == "b — chunk 1"


def test_chunking_version_bumped():
    assert Settings().chunking_version not in ("v1", "v2")

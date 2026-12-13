import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.chunking import chunk_structured, file_to_chunks
from app.config import CHUNK_WORDS


def words(c): return len(c.split())


def test_headings_split_sections_and_prefix():
    text = "# Alpha\n" + "alpha sentence here. " * 10 + "\n\n## Beta\n" + "beta sentence here. " * 10
    chunks = chunk_structured(text, "github_readme")
    assert len(chunks) == 2
    assert chunks[0].startswith("Alpha\n") and chunks[1].startswith("Beta\n")


def test_no_headings_single_chunk():
    chunks = chunk_structured("plain paragraph with enough characters to pass the minimum. " * 3, "local_doc")
    assert len(chunks) == 1


def test_long_text_is_bounded():
    chunks = chunk_structured("word " * 2000, "local_doc")
    assert chunks and all(words(c) <= CHUNK_WORDS for c in chunks)
    assert sum(words(c) for c in chunks) >= 2000


def test_long_sentences_packed_with_overlap():
    text = " ".join(f"Sentence number {i} has a few words in it." for i in range(400))
    chunks = chunk_structured(text, "local_doc")
    assert len(chunks) > 1
    assert all(words(c) <= CHUNK_WORDS for c in chunks)
    # overlap: the end of one chunk reappears at the start of the next
    last_line = chunks[0].splitlines()[-1]
    assert last_line in chunks[1].splitlines()


def test_tiny_text_dropped():
    assert chunk_structured("hi", "local_doc") == []


def test_empty_text():
    assert chunk_structured("", "local_doc") == []


def test_file_to_chunks_markdown(tmp_path):
    f = tmp_path / "R.md"
    f.write_text("# Title\n" + "content line that is long enough. " * 8)
    chunks = file_to_chunks(f, "github_readme", source_id="a/b", title="b", href="http://x")
    assert chunks[0].chunk_id == "a_b__0"
    assert chunks[0].href == "http://x" and chunks[0].title == "b — chunk 1"


def test_hash_in_code_fence_is_not_a_heading():
    text = "# Setup\nRun the following to install everything you need.\n```bash\n# install deps\nnpm install\n```\n"
    chunks = chunk_structured(text, "github_readme")
    assert len(chunks) == 1 and "# install deps" in chunks[0]


def test_chunking_version_bumped():
    from app.config import CHUNKING_VERSION
    assert CHUNKING_VERSION != "v1"

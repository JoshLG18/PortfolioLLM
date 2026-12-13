import json
import os

from app.chunking import Chunk
from app.config import Settings
from app.index_builder import IndexStore
from app.manifest import CorpusHasher, SourceManifest, SourceRef
from app.rebuild import RebuildService


def chunk(i=0):
    return Chunk(f"c{i}", "github_readme", "o/r", "T", "text " * 20, None, 20)


class FakeManifests:
    def build(self):
        return SourceManifest([SourceRef("github_readme", "o/r", "README.md", sha="s", download_url="u")])


class FakeLoader:
    def __init__(self, chunks): self.chunks = chunks
    def load(self, manifest): return self.chunks, []


class FakeBuilder:
    def build(self, chunks): return object()


class FakeStore(IndexStore):
    """Real pointer/prune logic; persist() just writes the pointer + chunks (no faiss needed)."""
    def persist(self, index_id, chunks, sparse, dense, corpus_hash=""):
        d = os.path.join(self.root, self.BY_ID_DIR, index_id)
        os.makedirs(d, exist_ok=True)
        json.dump([c.__dict__ for c in chunks], open(os.path.join(d, self.F_CHUNKS), "w"))
        meta = {"built_at": "now", "chunk_count": len(chunks), "embedding_dim": 3}
        self._write_json_atomic(os.path.join(self.root, self.CURRENT_POINTER), {
            "index_id": index_id, "path": os.path.join(self.BY_ID_DIR, index_id),
            "corpus_hash": corpus_hash, "built_at": "now", "chunk_count": len(chunks)})
        return meta


class Notifier:
    def __init__(self): self.calls = 0
    def notify(self): self.calls += 1; return True


def service(tmp_path, chunks):
    settings = Settings(index_data_dir=str(tmp_path))
    notifier = Notifier()
    svc = RebuildService(FakeManifests(), CorpusHasher(settings), FakeLoader(chunks),
                         FakeBuilder(), FakeBuilder(), FakeStore(settings), notifier)
    return svc, notifier


def test_build_then_skip_unchanged_then_force(tmp_path):
    svc, notifier = service(tmp_path, [chunk()])
    assert svc.rebuild()["outcome"] == "built" and notifier.calls == 1
    assert svc.rebuild()["outcome"] == "skipped_unchanged" and notifier.calls == 1
    assert svc.rebuild(force=True)["outcome"] == "built"
    st = svc.status()
    assert st["has_index"] and st["state"] == "idle" and st["chunk_count"] == 1


def test_empty_corpus_fails_and_keeps_existing(tmp_path):
    svc, _ = service(tmp_path, [])
    out = svc.rebuild()
    assert out["outcome"] == "failed" and svc.status()["state"] == "error"
    assert svc.store.read_pointer() is None


def test_exception_is_captured_and_lock_released(tmp_path):
    svc, _ = service(tmp_path, [chunk()])
    svc.loader = type("L", (), {"load": lambda self, m: (_ for _ in ()).throw(ValueError("boom"))})()
    assert svc.rebuild()["outcome"] == "failed" and "boom" in svc.status()["last_error"]
    assert not svc.is_building


def test_busy_when_locked(tmp_path):
    svc, _ = service(tmp_path, [chunk()])
    svc._rebuild_lock.acquire()
    assert svc.rebuild()["outcome"] == "busy"


def test_sources_view_flags_stale(tmp_path):
    svc, _ = service(tmp_path, [chunk()])
    svc.rebuild()
    view = svc.sources_view()
    assert view["stale"] is False and view["sources"][0]["in_current_index"] is True


def test_adopt_published_index(tmp_path):
    svc, _ = service(tmp_path, [chunk()])
    svc.rebuild()
    fresh = RebuildService(FakeManifests(), svc.hasher, svc.loader, svc.sparse, svc.dense, svc.store, Notifier())
    assert fresh.status()["index_id"] is None
    fresh.adopt_published_index()
    assert fresh.status()["index_id"] == svc.status()["index_id"]


def test_prune_keeps_newest_and_live(tmp_path):
    store = IndexStore(Settings(index_data_dir=str(tmp_path), index_retention=2))
    for name in ("20240101-a", "20240102-b", "20240103-c", ".staging-x"):
        os.makedirs(tmp_path / "by-id" / name)
    store.prune(current_index_id="20240103-c")
    assert sorted(os.listdir(tmp_path / "by-id")) == [".staging-x", "20240102-b", "20240103-c"]


def test_store_handles_missing_and_corrupt_pointer(tmp_path):
    store = IndexStore(Settings(index_data_dir=str(tmp_path)))
    assert store.read_pointer() is None and store.read_chunks() == []
    (tmp_path / "current.json").write_text("{bad")
    assert store.read_pointer() is None


def test_make_index_id_sortable():
    assert IndexStore.make_index_id("abcdef1234567890").endswith("-abcdef123456")

# ------------------------------------------------------------------------------------------------------
# Script Name: rebuild.py
# Description: RebuildService orchestrates resolve -> hash -> chunk -> build -> persist -> notify,
# guarded so only one rebuild runs at a time, and tracks status for /ingest/status.
# ------------------------------------------------------------------------------------------------------

import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import httpx

from .index_builder import DenseIndexBuilder, IndexStore, SparseIndexBuilder
from .loader import ChunkLoader
from .manifest import CorpusHasher, ManifestBuilder


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RebuildStatus:
    state: str = "idle"                      # idle | building | error
    index_id: str | None = None
    corpus_hash: str | None = None
    built_at: str | None = None
    chunk_count: int | None = None
    last_rebuild_started_at: str | None = None
    last_rebuild_finished_at: str | None = None
    last_rebuild_outcome: str | None = None  # built | skipped_unchanged | failed
    last_error: str | None = None
    source_errors: list[str] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)


class SearchNotifier:
    """Best-effort push so a new index goes live immediately instead of waiting for the search
    service's poll. Failure is not an error: search polls, and may not be up yet on cold start.
    """

    def __init__(self, base_url: str):
        self.base_url = base_url

    def notify(self) -> bool:
        try:
            httpx.post(f"{self.base_url}/search/reload", timeout=30.0).raise_for_status()
            return True
        except Exception as e:
            print(f"INFO: could not notify search service to reload ({e}); it will pick the index up by polling")
            return False


class RebuildService:
    def __init__(
        self,
        manifests: ManifestBuilder,
        hasher: CorpusHasher,
        loader: ChunkLoader,
        sparse: SparseIndexBuilder,
        dense: DenseIndexBuilder,
        store: IndexStore,
        notifier: SearchNotifier,
    ):
        self.manifests, self.hasher, self.loader = manifests, hasher, loader
        self.sparse, self.dense, self.store, self.notifier = sparse, dense, store, notifier

        # One build at a time: a build holds a SentenceTransformer and the full embedding matrix.
        self._rebuild_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._status = RebuildStatus()

    # -- status

    def _update(self, **fields) -> None:
        with self._status_lock:
            for key, value in fields.items():
                setattr(self._status, key, value)

    def status(self) -> dict:
        with self._status_lock:
            snapshot = asdict(self._status)
        pointer = self.store.read_pointer()
        return {**snapshot, "building": self.is_building, "has_index": pointer is not None, "current": pointer}

    @property
    def is_building(self) -> bool:
        return self._rebuild_lock.locked()

    def adopt_published_index(self) -> None:
        """Reflect an index already on the volume, so a restarted service doesn't look unbuilt."""
        pointer = self.store.read_pointer()
        if pointer:
            self._update(
                index_id=pointer.get("index_id"),
                corpus_hash=pointer.get("corpus_hash"),
                built_at=pointer.get("built_at"),
                chunk_count=pointer.get("chunk_count"),
            )

    # -- sources view

    def sources_view(self) -> dict:
        manifest = self.manifests.build()
        pointer = self.store.read_pointer() or {}
        current_hash = self.hasher.hash(manifest)
        indexed_ids = {c.get("source_id") for c in self.store.read_chunks()}

        return {
            "index_id": pointer.get("index_id"),
            "corpus_hash": current_hash,
            "indexed_corpus_hash": pointer.get("corpus_hash"),
            "stale": bool(pointer) and pointer.get("corpus_hash") != current_hash,
            "errors": manifest.errors,
            "sources": [
                {**s.as_dict(), "in_current_index": s.source_id in indexed_ids} for s in manifest.sources
            ],
        }

    # -- rebuild

    def rebuild_in_background(self, force: bool = False) -> None:
        threading.Thread(target=self.rebuild, kwargs={"force": force}, daemon=True).start()

    def rebuild(self, force: bool = False) -> dict:
        """Returns a result dict; `busy` (rather than queueing) if a rebuild is in flight."""
        if not self._rebuild_lock.acquire(blocking=False):
            return {"outcome": "busy", "detail": "a rebuild is already in progress"}

        try:
            return self._run(force)
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            self._update(state="error", last_error=detail, last_rebuild_finished_at=_now(),
                         last_rebuild_outcome="failed")
            return {"outcome": "failed", "detail": detail}
        finally:
            self._rebuild_lock.release()

    def _run(self, force: bool) -> dict:
        self._update(state="building", last_rebuild_started_at=_now(), last_error=None)

        manifest = self.manifests.build()
        corpus_hash = self.hasher.hash(manifest)
        self._update(source_errors=manifest.errors)

        pointer = self.store.read_pointer()

        # Skip when nothing upstream changed; a matching hash is meaningless if the artifacts were wiped.
        if not force and pointer and pointer.get("corpus_hash") == corpus_hash and self.store.read_chunks():
            self._update(state="idle", last_rebuild_finished_at=_now(), last_rebuild_outcome="skipped_unchanged")
            return {
                "outcome": "skipped_unchanged",
                "index_id": pointer.get("index_id"),
                "corpus_hash": corpus_hash,
                "chunk_count": pointer.get("chunk_count"),
            }

        chunks, parse_errors = self.loader.load(manifest)
        self._update(parse_errors=parse_errors)

        if not chunks:
            # Publishing an empty index would take a working search service down.
            message = "no chunks produced from any source; keeping the existing index"
            self._update(state="error", last_error=message, last_rebuild_finished_at=_now(),
                         last_rebuild_outcome="failed")
            return {"outcome": "failed", "detail": message,
                    "source_errors": manifest.errors, "parse_errors": parse_errors}

        sparse = self.sparse.build(chunks)
        dense = self.dense.build(chunks)

        index_id = self.store.make_index_id(corpus_hash)
        meta = self.store.persist(index_id, chunks, sparse, dense, corpus_hash=corpus_hash)
        notified = self.notifier.notify()

        self._update(state="idle", index_id=index_id, corpus_hash=corpus_hash, built_at=meta["built_at"],
                     chunk_count=meta["chunk_count"], last_rebuild_finished_at=_now(),
                     last_rebuild_outcome="built")

        return {
            "outcome": "built",
            "index_id": index_id,
            "corpus_hash": corpus_hash,
            "chunk_count": meta["chunk_count"],
            "embedding_dim": meta["embedding_dim"],
            "search_notified": notified,
            "source_errors": manifest.errors,
            "parse_errors": parse_errors,
        }

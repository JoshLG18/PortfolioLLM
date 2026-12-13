# ------------------------------------------------------------------------------------------------------
# Script Name: index_manager.py
# Description: IndexManager owns the currently loaded index. It is swapped wholesale on reload,
# never mutated, so a request holding a reference keeps a complete, consistent index for its
# whole lifetime. A background thread polls as a fallback to ingestion's push (POST /search/reload).
# ------------------------------------------------------------------------------------------------------

import threading
from datetime import datetime, timezone

from .config import Settings
from .index_loader import IndexLoader, IndexNotReadyError, LoadedIndex


class IndexManager:
    def __init__(self, loader: IndexLoader, settings: Settings):
        self.loader = loader
        self.settings = settings
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._index: LoadedIndex | None = None
        self.load_error: str | None = None
        self.last_checked_at: str | None = None

    @property
    def current(self) -> LoadedIndex | None:
        with self._lock:
            return self._index

    def _record(self, error: str | None = None) -> None:
        with self._lock:
            self.load_error = error
            self.last_checked_at = datetime.now(timezone.utc).isoformat()

    def reload(self, force: bool = False) -> bool:
        """(Re)load the published index. Returns True if the in-memory index changed."""
        current = self.current

        if not force and not self.loader.has_new_index(current.index_id if current else None):
            self._record(self.load_error)
            return False

        try:
            loaded = self.loader.load()
        except IndexNotReadyError as e:
            self._record(str(e))
            return False
        except Exception as e:
            # corrupt/partial artifacts etc.: keep serving whatever is already loaded
            print(f"WARNING: index reload failed: {type(e).__name__}: {e}")
            self._record(f"{type(e).__name__}: {e}")
            return False

        with self._lock:
            changed = self._index is None or self._index.index_id != loaded.index_id
            self._index = loaded
        self._record(None)

        if changed:
            print(f"INFO: search service now serving index {loaded.index_id} ({len(loaded)} chunks)")
        return changed

    def start_polling(self) -> None:
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _poll_loop(self) -> None:
        s = self.settings
        while not self._stop.is_set():
            interval = s.poll_interval_loaded_seconds if self.current else s.poll_interval_unloaded_seconds
            if self._stop.wait(interval):
                break
            self.reload(force=False)

    def health(self) -> dict:
        loaded = self.current
        return {
            "status": "ok" if loaded else "degraded",
            "index_id": loaded.index_id if loaded else None,
            "loaded": loaded is not None,
            "chunk_count": len(loaded) if loaded else 0,
            "load_error": self.load_error,
            "last_checked_at": self.last_checked_at,
        }

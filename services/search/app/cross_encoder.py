import threading


class CrossEncoderProvider:
    """Lazily loads the cross-encoder once (thread-safe). Query-dependent, so it is never
    persisted to the index volume; reranking always happens at serve time.
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def get(self):
        if self._model is None:
            with self._lock:
                if self._model is None:  # re-check: another thread may have won the race
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name)
        return self._model

    def predict(self, pairs: list[list[str]]):
        return self.get().predict(pairs, batch_size=32, show_progress_bar=False)

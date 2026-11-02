import threading

from sentence_transformers import CrossEncoder

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_cross_encoder = None
_lock = threading.Lock()


def get_cross_encoder() -> CrossEncoder:
    """Lazy-loaded once at process startup. Query-dependent — never persisted
    to the index volume; reranking always happens at serve time.
    """
    global _cross_encoder

    if _cross_encoder is None:
        with _lock:
            if _cross_encoder is None:  # re-check: another thread may have won the race
                _cross_encoder = CrossEncoder(CROSS_ENCODER_NAME)

    return _cross_encoder

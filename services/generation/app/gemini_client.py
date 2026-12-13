# ------------------------------------------------------------------------------------------------------
# Script Name: gemini_client.py
# Description: GeminiClient wraps the Gemini generative model behind a small interface so the
# rest of the service (and tests) can depend on `LanguageModel` instead of the SDK.
# ------------------------------------------------------------------------------------------------------

import os
import threading
from abc import ABC, abstractmethod


class LanguageModel(ABC):
    """Anything that can turn a prompt into text."""

    name: str

    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.3) -> str: ...


class GeminiClient(LanguageModel):
    def __init__(self, model_name: str | None = None, api_key: str | None = None):
        self.name = model_name or os.environ.get("GENERATION_MODEL", "").strip() or "gemini-2.5-flash"
        self._api_key = api_key
        self._model = None
        self._lock = threading.Lock()

    def _client(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    import google.generativeai as genai  # lazy: keeps import-time light for tests

                    genai.configure(api_key=self._api_key or os.environ.get("GEMINI_API_KEY"))
                    self._model = genai.GenerativeModel(self.name)
        return self._model

    def generate(self, prompt: str, temperature: float = 0.3) -> str:
        result = self._client().generate_content(
            prompt,
            generation_config={"temperature": temperature, "top_p": 0.95},
        )
        return (result.text or "").strip()

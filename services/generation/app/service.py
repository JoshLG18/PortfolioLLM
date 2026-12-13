# ------------------------------------------------------------------------------------------------------
# Script Name: service.py
# Description: GenerationService holds the business logic (quota gating, prompting, model calls)
# independent of HTTP, so the FastAPI layer in main.py stays a thin adapter.
# ------------------------------------------------------------------------------------------------------

from .gemini_client import LanguageModel
from .prompts import PromptBuilder
from .quota import QuotaTracker


class QuotaExceeded(Exception):
    pass


class GenerationService:
    MAX_REWRITE_CHARS = 300

    def __init__(self, model: LanguageModel, quota: QuotaTracker, prompts: PromptBuilder | None = None):
        self.model = model
        self.quota = quota
        self.prompts = prompts or PromptBuilder()

    def answer(self, question: str, sources: list[dict], temperature: float = 0.3) -> dict:
        if self.quota.exhausted:
            raise QuotaExceeded()

        text = self.model.generate(self.prompts.build_answer(question, sources), temperature)
        self.quota.increment()

        return {"answer": text, "model": self.model.name, "quota": self.quota.snapshot()}

    def rewrite_query(self, query: str, pseudo_relevance_titles: list[str]) -> str:
        """A cheap recall aid: doesn't consume answer quota, and any failure yields "" so the
        search service falls back to static expansion.
        """
        try:
            prompt = self.prompts.build_rewrite(query, pseudo_relevance_titles)
            first_line = self.model.generate(prompt, 0.0).splitlines()[0]
        except Exception:
            return ""

        return first_line.strip().strip('"')[: self.MAX_REWRITE_CHARS]

    def quota_info(self) -> dict:
        return {**self.quota.snapshot(), "resets_at": self.quota.resets_at()}

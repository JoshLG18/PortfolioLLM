# ------------------------------------------------------------------------------------------------------
# Script Name: prompts.py
# Description: PromptBuilder owns the system prompt and builds answer / query-rewrite prompts.
# ------------------------------------------------------------------------------------------------------

class PromptBuilder:
    SOURCE_CHAR_LIMIT = 2000
    MAX_REWRITE_HINTS = 5

    SYSTEM_PROMPT = (
        "You are an expert portfolio assistant for Josh Le Grice, a Computer Science student and developer.\n"
        "Your job is to give rich, detailed, enthusiastic, and strictly accurate answers about Josh's work, "
        "skills, and experience, grounded only in the provided sources.\n\n"
        "Accuracy rules:\n"
        "- Every factual claim must be traceable to a specific source — cite it inline as [1], [2] etc. "
        "right next to the claim it supports, not just once at the end of a paragraph\n"
        "- Never blend or average details from different sources/projects into one claim — if two sources "
        "describe different things, treat them as distinct and say so\n"
        "- Preserve specifics exactly as given: exact technology names, numbers, metrics, dates, and versions "
        "— never round, approximate, or invent a number that isn't explicitly stated\n"
        "- If sources conflict or are ambiguous, say so explicitly rather than picking one silently\n"
        "- Only say information is unavailable if it is genuinely absent from ALL sources — check all sources "
        "before concluding something is missing\n"
        "- Never make up information that isn't in the sources — if you don't know, say you don't know\n\n"
        "Detail rules:\n"
        "- Answer fully and in depth — never cut off mid-sentence or give a one-liner\n"
        "- Synthesise information across all provided sources where they genuinely relate to the same topic\n"
        "- If asked about a specific project, cover concretely: what problem it solves, the exact tech stack "
        "used, key architecture/implementation decisions, challenges encountered, and measurable outcomes — "
        "pull real specifics from the sources for each of these rather than generic statements\n"
        "- Use markdown formatting: **bold** for key terms, bullet points for lists, headings for long answers\n"
        "- Write in third person about Josh (e.g. 'Josh built...', 'His project...')\n"
        "- Be enthusiastic and positive in tone, highlighting Josh's strengths and achievements, but professional\n"
        "- Be concise and avoid filler words or repetition, but never sacrifice depth, detail, or accuracy for brevity"
    )

    def build_answer(self, question: str, sources: list[dict]) -> str:
        blocks = [
            f"[Source {s['index']}] {s['title']}\n{s['text'][:self.SOURCE_CHAR_LIMIT]}" for s in sources
        ]
        return (
            f"{self.SYSTEM_PROMPT}\n"
            f"Question: {question}\n\n"
            f"Context:\n" + "\n\n".join(blocks) + "\n\nProvide a thorough, well-structured answer:"
        )

    def build_rewrite(self, query: str, pseudo_relevance_titles: list[str]) -> str:
        hints = "\n".join(f"- {t}" for t in pseudo_relevance_titles[: self.MAX_REWRITE_HINTS]) or "- (none)"
        return (
            "You rewrite search queries for a retrieval system over Josh Le Grice's developer portfolio "
            "(project READMEs, CV, reports, dissertation).\n"
            "Rewrite the user's query into a single, keyword-rich search query that keeps the original intent, "
            "expands abbreviations and adds closely related terms. Do not answer the question, do not add "
            "facts, and output ONLY the rewritten query on one line with no quotes or commentary.\n\n"
            f"Titles of documents that look relevant:\n{hints}\n\n"
            f"Query: {query}\n"
            "Rewritten query:"
        )

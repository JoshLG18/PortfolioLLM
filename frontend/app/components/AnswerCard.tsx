import { renderMarkdownLite } from "../lib/markdown";

// Ported from legacy/app.py:889-906. Renders the markdown answer (the system prompt in
// generation/app/prompts.py asks the model for **bold**/bullets/headings), plus the error
// and quota-exceeded states that used to be separate inline blocks in app.py.
export interface AnswerState {
  status: "idle" | "loading" | "no_results" | "quota_exceeded" | "error" | "done";
  answer?: string | null;
  detail?: string;
  limit?: number;
}

export default function AnswerCard({ state }: { state: AnswerState }) {
  if (state.status === "idle") return null;

  if (state.status === "loading") {
    return <div className="answer-card">Retrieving…</div>;
  }

  if (state.status === "no_results") {
    return (
      <div className="answer-card error">
        No relevant information was found in the portfolio for that question.
      </div>
    );
  }

  if (state.status === "quota_exceeded") {
    return (
      <div className="answer-card error">
        Daily quota of {state.limit ?? "the"} requests reached. Resets tomorrow.
      </div>
    );
  }

  if (state.status === "error") {
    return (
      <div className="answer-card error">
        <strong style={{ color: "var(--red)" }}>Error:</strong> {state.detail ?? "Something went wrong."}
      </div>
    );
  }

  if (!state.answer) {
    return <div className="answer-card error">No answer returned.</div>;
  }

  return (
    <>
      <div className="section-label">Answer</div>
      <div className="answer-card">{renderMarkdownLite(state.answer)}</div>
    </>
  );
}

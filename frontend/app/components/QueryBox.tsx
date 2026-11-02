"use client";

import { useState } from "react";

// Ported from legacy/app.py:866-871 - a single text input + submit, calling back up to
// the parent (which owns the query lifecycle) rather than calling POST /api/ask itself,
// so the result can be shared with AnswerCard/SourcesList/RetrievedChunks as sibling props.
export default function QueryBox({
  onSubmit,
  loading,
}: {
  onSubmit: (query: string) => void;
  loading: boolean;
}) {
  const [value, setValue] = useState("");

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = value.trim();
    if (trimmed && !loading) onSubmit(trimmed);
  }

  return (
    <div>
      <div className="section-label">Query</div>
      <form className="query-form" onSubmit={handleSubmit}>
        <input
          className="text-input"
          type="text"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder="Ask something about the portfolio…"
          aria-label="Ask a question"
          disabled={loading}
        />
        <button className="btn" type="submit" disabled={loading || !value.trim()}>
          {loading ? "Working…" : "Ask"}
        </button>
      </form>
    </div>
  );
}

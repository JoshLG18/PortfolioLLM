"use client";

import { useState } from "react";
import Header from "./components/Header";
import QueryBox from "./components/QueryBox";
import AnswerCard, { AnswerState } from "./components/AnswerCard";
import SourcesList from "./components/SourcesList";
import RetrievedChunks from "./components/RetrievedChunks";
import QuotaBadge from "./components/QuotaBadge";
import SettingsPanel, { IndexStatus } from "./components/SettingsPanel";
import { AskSettings, DEFAULT_SETTINGS, RetrievedChunk, SourceRef } from "./lib/types";

// Query flow ported from legacy/app.py:865-971. page.tsx owns the whole lifecycle (query
// settings, in-flight state, and the results) because AnswerCard/SourcesList/RetrievedChunks
// are siblings that each need a slice of the same response, not children of QueryBox.
export default function HomePage() {
  const [settings, setSettings] = useState<AskSettings>(DEFAULT_SETTINGS);
  const [answerState, setAnswerState] = useState<AnswerState>({ status: "idle" });
  const [sources, setSources] = useState<SourceRef[]>([]);
  const [retrieved, setRetrieved] = useState<RetrievedChunk[]>([]);
  const [quotaRefreshKey, setQuotaRefreshKey] = useState(0);

  async function handleSubmit(query: string) {
    setAnswerState({ status: "loading" });
    setSources([]);
    setRetrieved([]);

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          top_k: settings.topK,
          rewrite_query: settings.rewriteQuery,
        }),
      });

      const body = await response.json().catch(() => null);

      if (!response.ok) {
        if (response.status === 429) {
          setAnswerState({ status: "quota_exceeded", limit: body?.limit });
        } else {
          setAnswerState({ status: "error", detail: body?.detail ?? body?.error ?? "Request failed." });
        }
        return;
      }

      if (body.no_results) {
        setAnswerState({ status: "no_results" });
        return;
      }

      setAnswerState({ status: "done", answer: body.answer });
      setSources(body.sources ?? []);
      setRetrieved(body.retrieved ?? []);
    } catch (e) {
      setAnswerState({ status: "error", detail: String(e) });
    } finally {
      // quota changes as a side effect of generation (success or quota_exceeded both
      // reflect the latest server-side count); a network failure before generation ran
      // leaves it unchanged, so refetching is always safe.
      setQuotaRefreshKey((k) => k + 1);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <SettingsPanel settings={settings} onChange={setSettings} />
        <QuotaBadge refreshKey={quotaRefreshKey} />
        <IndexStatus />
      </aside>

      <main className="main-content">
        <Header />

        <div className="rule">
          <div className="rule-diamond" />
        </div>

        <span className="rag-title">Portfolio RAG</span>

        <QueryBox onSubmit={handleSubmit} loading={answerState.status === "loading"} />

        <AnswerCard state={answerState} />

        {answerState.status === "done" && (
          <>
            <SourcesList sources={sources} />
            <RetrievedChunks chunks={retrieved} show={settings.showChunks} showScores={settings.showScores} />
          </>
        )}
      </main>
    </div>
  );
}

"use client";

import { useEffect, useRef, useState } from "react";
import ChatHeader from "./components/ChatHeader";
import Hero from "./components/Hero";
import InputBar from "./components/InputBar";
import MessageBubble from "./components/MessageBubble";
import { ChatMessage, HeaderData, REWRITE_QUERY, TOP_K } from "./lib/types";

let nextId = 0;
const newId = () => `m${Date.now()}-${nextId++}`;

export default function HomePage() {
  const [header, setHeader] = useState<HeaderData | null>(null);
  const [headerLoaded, setHeaderLoaded] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [quotaRefreshKey, setQuotaRefreshKey] = useState(0);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;

    fetch("/api/header")
      .then((res) => (res.ok ? res.json() : null))
      .then((body: HeaderData | null) => {
        if (!cancelled) setHeader(body);
      })
      .catch(() => {
        if (!cancelled) setHeader(null);
      })
      .finally(() => {
        if (!cancelled) setHeaderLoaded(true);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  function updateAssistant(id: string, patch: Partial<ChatMessage>) {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  }

  async function handleAsk(query: string) {
    const userId = newId();
    const assistantId = newId();

    setMessages((prev) => [
      ...prev,
      { id: userId, role: "user", text: query },
      { id: assistantId, role: "assistant", status: "loading" },
    ]);
    setLoading(true);

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: TOP_K, rewrite_query: REWRITE_QUERY }),
      });

      const body = await response.json().catch(() => null);

      if (!response.ok) {
        if (response.status === 429) {
          updateAssistant(assistantId, { status: "quota_exceeded", limit: body?.limit });
        } else {
          updateAssistant(assistantId, {
            status: "error",
            detail: body?.detail ?? body?.error ?? "Request failed.",
          });
        }
        return;
      }

      if (body.no_results) {
        updateAssistant(assistantId, { status: "no_results" });
        return;
      }

      updateAssistant(assistantId, {
        status: "done",
        text: body.answer,
        sources: body.sources ?? [],
      });
    } catch (e) {
      updateAssistant(assistantId, { status: "error", detail: String(e) });
    } finally {
      setLoading(false);
      // quota changes as a side effect of generation (success or quota_exceeded both
      // reflect the latest server-side count); a network failure before generation ran
      // leaves it unchanged, so refetching is always safe.
      setQuotaRefreshKey((k) => k + 1);
    }
  }

  return (
    <div className="app">
      <ChatHeader header={header} quotaRefreshKey={quotaRefreshKey} />

      <div className="thread-scroll">
        <div className="thread-inner">
          <Hero header={header} loaded={headerLoaded} onAsk={handleAsk} showSuggestions={messages.length === 0} />

          {messages.map((m) => (
            <MessageBubble key={m.id} message={m} />
          ))}

          <div ref={bottomRef} />
        </div>
      </div>

      <InputBar onSubmit={handleAsk} loading={loading} />
    </div>
  );
}

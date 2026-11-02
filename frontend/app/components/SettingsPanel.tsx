"use client";

import { useEffect, useState } from "react";
import type { AskSettings, IngestStatus } from "../lib/types";

// Ported from legacy/app.py:475-479 (top-k slider, show-chunks/show-CE-score checkboxes,
// plus a new LLM-query-rewrite toggle wired to search's rewrite_query flag).
export default function SettingsPanel({
  settings,
  onChange,
}: {
  settings: AskSettings;
  onChange: (next: AskSettings) => void;
}) {
  return (
    <div>
      <div className="sb-heading" style={{ marginTop: 6 }}>
        ⚙ Settings
      </div>

      <div className="setting-row">
        <label htmlFor="top-k">Top-k chunks</label>
        <input
          id="top-k"
          type="range"
          min={1}
          max={10}
          value={settings.topK}
          onChange={(e) => onChange({ ...settings, topK: Number(e.target.value) })}
        />
        <span className="setting-value">{settings.topK}</span>
      </div>

      <div className="setting-row">
        <label htmlFor="show-chunks">Show retrieved chunks</label>
        <input
          id="show-chunks"
          type="checkbox"
          checked={settings.showChunks}
          onChange={(e) => onChange({ ...settings, showChunks: e.target.checked })}
        />
      </div>

      <div className="setting-row">
        <label htmlFor="show-scores">Show CE score metrics</label>
        <input
          id="show-scores"
          type="checkbox"
          checked={settings.showScores}
          onChange={(e) => onChange({ ...settings, showScores: e.target.checked })}
        />
      </div>

      <div className="setting-row">
        <label htmlFor="rewrite-query">LLM query rewrite</label>
        <input
          id="rewrite-query"
          type="checkbox"
          checked={settings.rewriteQuery}
          onChange={(e) => onChange({ ...settings, rewriteQuery: e.target.checked })}
        />
      </div>
    </div>
  );
}

// Legacy's sidebar "Documents" section (legacy/app.py:503-506) listed local docs/* files;
// there is no local docs folder in this architecture (sources come from GitHub - see
// services/ingestion/app/hashing.py), so it's replaced with a live index status pulled
// from /api/status instead. Exported separately so page.tsx can place it after QuotaBadge,
// matching legacy's sidebar order (Settings, Quota, Documents).
export function IndexStatus() {
  const [status, setStatus] = useState<IngestStatus | null>(null);

  useEffect(() => {
    let cancelled = false;

    const poll = () => {
      fetch("/api/status")
        .then((res) => (res.ok ? res.json() : null))
        .then((body: IngestStatus | null) => {
          if (!cancelled) setStatus(body);
        })
        .catch(() => {
          if (!cancelled) setStatus(null);
        });
    };

    poll();
    const interval = setInterval(poll, 15_000);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  return (
    <div>
      <div className="sb-heading">◈ Index</div>
      {status ? (
        <>
          <div className="doc-row">
            <span className="doc-bullet">▸</span>
            <span className="doc-name">
              {status.building ? "Rebuilding…" : status.has_index ? "Ready" : "Not built yet"}
            </span>
          </div>
          {status.has_index && (
            <div className="doc-row">
              <span className="doc-bullet">▸</span>
              <span className="doc-name">{status.chunk_count} chunks indexed</span>
            </div>
          )}
          {status.last_error && (
            <div className="doc-row">
              <span className="doc-bullet" style={{ color: "var(--red)" }}>
                ▸
              </span>
              <span className="doc-name">{status.last_error}</span>
            </div>
          )}
        </>
      ) : (
        <span style={{ fontSize: ".82rem", color: "var(--muted)" }}>Unavailable</span>
      )}
    </div>
  );
}

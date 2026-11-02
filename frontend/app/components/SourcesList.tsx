import type { SourceRef } from "../lib/types";

// Ported from legacy/app.py:943-962. Dedup by source happens in app/api/ask/route.ts
// (mirroring the original's seen_files logic), so this just renders what it's given.
export default function SourcesList({ sources }: { sources: SourceRef[] }) {
  if (!sources.length) return null;

  return (
    <details className="expander">
      <summary>Sources</summary>
      <div>
        {sources.map((s) => (
          <div className="source-row" key={s.index}>
            <span className="source-idx">[{s.index}]</span>
            {s.href ? (
              <a className="source-title" href={s.href} target="_blank" rel="noopener noreferrer">
                {s.title}
              </a>
            ) : (
              <span className="source-title">{s.title}</span>
            )}
            <span className="source-meta">{s.source_id}</span>
          </div>
        ))}
      </div>
    </details>
  );
}

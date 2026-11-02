import type { RetrievedChunk } from "../lib/types";

// Ported from legacy/app.py:908-941 - both the cross-encoder score metric row
// (SHOW_DIAG) and the retrieved-chunks expander (SHOW_CHUNKS) live here since they're
// both views over the same ranked chunk list and both gated by SettingsPanel checkboxes.
export default function RetrievedChunks({
  chunks,
  show,
  showScores,
}: {
  chunks: RetrievedChunk[];
  show: boolean;
  showScores: boolean;
}) {
  if (!chunks.length) return null;

  return (
    <>
      {showScores && (
        <>
          <div className="section-label">Cross-Encoder Scores</div>
          <div className="metric-row">
            {chunks.slice(0, 8).map((c) => (
              <div className="metric" key={c.chunk_id}>
                <div className="metric-label">{c.title.split(" — ").pop()}</div>
                <div className="metric-value">{c.score.toFixed(2)}</div>
              </div>
            ))}
          </div>
        </>
      )}

      {show && (
        <details className="expander" open>
          <summary>Retrieved Chunks</summary>
          <div>
            {chunks.map((c, i) => {
              const color = c.score > 5 ? "var(--green)" : c.score > 0 ? "var(--gold)" : "var(--muted)";
              const text = c.text.length > 400 ? `${c.text.slice(0, 400)}…` : c.text;

              return (
                <div className="chunk-card" key={c.chunk_id}>
                  <div className="chunk-head">
                    <span className="chunk-title">
                      [{i + 1}] {c.title}
                    </span>
                    <span className="chunk-score" style={{ color }}>
                      CE {c.score.toFixed(3)}
                    </span>
                  </div>
                  <div className="chunk-body">{text}</div>
                </div>
              );
            })}
          </div>
        </details>
      )}
    </>
  );
}

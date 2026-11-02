import type { HeaderData } from "../lib/types";

const SUGGESTIONS = [
  "What did Josh build for the limit order book?",
  "Tell me about his dissertation",
  "What's his experience with C++?",
];

// Shown only before the first message (page.tsx swaps this out for the chat thread once
// `messages.length > 0`). Content comes from GET /api/header, which scrapes the live
// portfolio website - see services/ingestion/app/header_fetch.py - rather than a hardcoded
// copy that drifts out of sync with the real site.
export default function Hero({
  header,
  loaded,
  onAsk,
}: {
  header: HeaderData | null;
  loaded: boolean;
  onAsk: (query: string) => void;
}) {
  // Avoid a flash of fallback content while the fetch is still in flight.
  if (!loaded) return null;

  const name = header?.name || "Josh Le Grice";
  const role = header?.role || "Ask me anything about his projects, skills, and experience.";
  const stats = header?.stats ?? {};
  const statEntries = Object.entries(stats);

  return (
    <div className="welcome">
      {header?.photo_url ? (
        <img className="welcome-photo" src={header.photo_url} alt={name} />
      ) : (
        <div className="welcome-photo-placeholder">
          {name
            .split(" ")
            .map((p) => p[0])
            .join("")
            .slice(0, 2)
            .toUpperCase()}
        </div>
      )}

      {header?.eyebrow && <div className="welcome-eyebrow">{header.eyebrow}</div>}
      <h1 className="welcome-name">{name}</h1>
      <p className="welcome-role">{role}</p>

      {header && header.ctas.length > 0 && (
        <div className="welcome-ctas">
          {header.ctas.map((cta, i) => (
            <a
              key={cta.href}
              className={`cta-btn ${i === 0 ? "primary" : "secondary"}`}
              href={cta.href}
              target="_blank"
              rel="noopener noreferrer"
            >
              {cta.label}
            </a>
          ))}
        </div>
      )}

      {statEntries.length > 0 && (
        <div className="welcome-stats">
          {statEntries.map(([label, value]) => (
            <div className="welcome-stat" key={label}>
              <div className="k">{value}</div>
              <div className="t">{label}</div>
            </div>
          ))}
        </div>
      )}

      <div className="welcome-suggestions">
        {SUGGESTIONS.map((s) => (
          <button key={s} className="suggestion-chip" onClick={() => onAsk(s)}>
            {s}
          </button>
        ))}
      </div>
    </div>
  );
}

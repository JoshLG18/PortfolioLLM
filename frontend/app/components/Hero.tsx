import type { HeaderData } from "../lib/types";

const SUGGESTIONS = [
  "What did Josh build for the limit order book?",
  "Tell me about his dissertation",
  "What's his experience with C++?",
];

const STAT_LABELS: Record<string, string> = {
  projects: "Projects",
  featured: "Featured",
};

// Always visible above the thread - it does not disappear once a conversation starts.
// Layout/content mirrors the portfolio site's own .hero block - photo + eyebrow/name/
// role/CTAs/statbar - fetched live from GET /api/header rather than a hardcoded copy;
// see services/ingestion/app/header_fetch.py. The "Try asking" suggestions are the one
// part that's pre-conversation only - no point re-suggesting starter questions once the
// thread already has messages.
export default function Hero({
  header,
  loaded,
  onAsk,
  showSuggestions,
}: {
  header: HeaderData | null;
  loaded: boolean;
  onAsk: (query: string) => void;
  showSuggestions: boolean;
}) {
  // Avoid a flash of fallback content while the fetch is still in flight.
  if (!loaded) return null;

  const name = header?.name || "Josh Le Grice";
  const role = header?.role || "Ask me anything about his projects, skills, and experience.";
  const statEntries = Object.entries(header?.stats ?? {});

  return (
    <>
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

        <div>
          {header?.eyebrow && <p className="welcome-eyebrow">{header.eyebrow}</p>}
          <h1 className="welcome-name">{name}</h1>
          <p className="welcome-role">{role}</p>

          {header && header.ctas.length > 0 && (
            <div className="welcome-ctas">
              {header.ctas.map((cta, i) => (
                <a
                  key={cta.href}
                  className={`btn ${i === 0 ? "primary" : "secondary"}`}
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
              {statEntries.map(([key, value]) => (
                <div className="stat" key={key}>
                  <div className="k">{value}</div>
                  <div className="t">{STAT_LABELS[key] ?? key}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="rule">
        <div className="rule-diamond" />
      </div>

      {showSuggestions && (
        <>
          <div className="welcome-suggestions-label">Try asking</div>
          <div className="welcome-suggestions">
            {SUGGESTIONS.map((s) => (
              <button key={s} className="chip" onClick={() => onAsk(s)}>
                {s}
              </button>
            ))}
          </div>
        </>
      )}
    </>
  );
}

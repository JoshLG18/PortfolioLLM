import QuotaBadge from "./QuotaBadge";
import type { HeaderData } from "../lib/types";

// Slim, always-visible top bar. Replaces the old full-width hero-at-the-top layout - the
// hero now only shows once, before the first message (see Hero.tsx), and this bar is what
// stays on screen once the conversation starts.
export default function ChatHeader({
  header,
  quotaRefreshKey,
}: {
  header: HeaderData | null;
  quotaRefreshKey: number;
}) {
  const name = header?.name || "Portfolio Assistant";
  const initial = name.trim().charAt(0).toUpperCase() || "P";

  return (
    <header className="chat-header">
      <div className="chat-header-brand">
        {header?.photo_url ? (
          <img className="chat-header-avatar" src={header.photo_url} alt={name} />
        ) : (
          <div className="chat-header-avatar-fallback">{initial}</div>
        )}
        <div>
          <div className="chat-header-title">{name}</div>
          {header?.role && <div className="chat-header-subtitle">{header.eyebrow || header.role}</div>}
        </div>
      </div>

      <QuotaBadge refreshKey={quotaRefreshKey} />
    </header>
  );
}

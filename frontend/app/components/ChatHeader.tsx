import QuotaBadge from "./QuotaBadge";
import ThemeToggle from "./ThemeToggle";
import type { HeaderData } from "../lib/types";

// Ported from the portfolio site's own <header> (.brand logo mark + serif brand-name,
// theme toggle on the right) rather than a generic chat-app top bar.
export default function ChatHeader({
  header,
  quotaRefreshKey,
}: {
  header: HeaderData | null;
  quotaRefreshKey: number;
}) {
  const name = header?.name || "Josh Le Grice";
  const initials = name
    .split(" ")
    .map((p) => p[0])
    .join("")
    .slice(0, 3)
    .toUpperCase();

  return (
    <header className="chat-header">
      <div className="chat-header-brand">
        <div className="logo">{initials}</div>
        <div>
          <div className="brand-name">{name}</div>
          {header?.eyebrow && <div className="chat-header-subtitle">{header.eyebrow}</div>}
        </div>
      </div>

      <div className="chat-header-right">
        <QuotaBadge refreshKey={quotaRefreshKey} />
        <ThemeToggle />
      </div>
    </header>
  );
}

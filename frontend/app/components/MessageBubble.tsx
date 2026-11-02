import { renderMarkdownLite } from "../lib/markdown";
import type { ChatMessage } from "../lib/types";

export default function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="msg">
        <div className="msg-row-user">
          <div className="msg-bubble-user">{message.text}</div>
        </div>
      </div>
    );
  }

  return (
    <div className="msg">
      {message.status === "loading" && (
        <div className="msg-loading">
          Thinking
          <span className="msg-loading-dots">
            <span />
            <span />
            <span />
          </span>
        </div>
      )}

      {message.status === "no_results" && (
        <div className="msg-no-results">
          No relevant information was found in the portfolio for that question.
        </div>
      )}

      {message.status === "quota_exceeded" && (
        <div className="msg-quota">
          Daily quota of {message.limit ?? "the"} requests reached. Resets tomorrow.
        </div>
      )}

      {message.status === "error" && (
        <div className="msg-error">{message.detail ?? "Something went wrong."}</div>
      )}

      {message.status === "done" && message.text && (
        <>
          <div className="msg-assistant">{renderMarkdownLite(message.text, message.sources)}</div>

          {message.sources && message.sources.length > 0 && (
            <div className="sources">
              {message.sources.map((s) => (
                <a
                  key={s.index}
                  className="source-chip"
                  href={s.href ?? undefined}
                  target={s.href ? "_blank" : undefined}
                  rel={s.href ? "noopener noreferrer" : undefined}
                  title={s.source_id}
                >
                  <span className="source-chip-idx">[{s.index}]</span>
                  <span className="source-chip-title">{s.title}</span>
                </a>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}

import type { ReactNode } from "react";
import type { SourceRef } from "./types";

// Small markdown renderer covering the subset generation/app/prompts.py's SYSTEM_PROMPT
// asks the model to use for long-form answers - headings, bold/italic emphasis, bullet
// and numbered lists, blockquotes, horizontal rules, inline code - plus one thing no
// markdown library gives you for free: turning "[1]" / "[1, 2]" citation markers into
// real links to the matching entry in `sources`, so a citation is clickable in place
// rather than only readable via the chip row at the end of the message.
// Deliberately not a general markdown parser (and not pulling in a markdown + sanitizer
// dependency pair) - the output is grounded, system-prompted model text, not arbitrary
// user HTML, so a small safe subset is the right amount of power.

function renderInline(text: string, keyPrefix: string, sourcesByIndex: Map<number, SourceRef>): ReactNode[] {
  const nodes: ReactNode[] = [];
  // Order matters: bold (**) must be tried before italic (*) so "**x**" isn't consumed
  // one star at a time; citations before plain brackets (there are no plain brackets
  // in this output, but keeping citation detection separate from code keeps each branch
  // simple); code last.
  const pattern = /\*\*(.+?)\*\*|\*(.+?)\*|\[(\d+(?:\s*,\s*\d+)*)\]|`(.+?)`/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let i = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }

    if (match[1] !== undefined) {
      nodes.push(<strong key={`${keyPrefix}-b${i++}`}>{match[1]}</strong>);
    } else if (match[2] !== undefined) {
      nodes.push(<em key={`${keyPrefix}-i${i++}`}>{match[2]}</em>);
    } else if (match[3] !== undefined) {
      const numbers = match[3].split(",").map((n) => parseInt(n.trim(), 10));
      nodes.push(
        <span className="citation-group" key={`${keyPrefix}-cg${i++}`}>
          [
          {numbers.map((n, j) => {
            const source = sourcesByIndex.get(n);
            return (
              <span key={n}>
                {j > 0 && ","}
                {source ? (
                  <a
                    className="citation"
                    href={source.href ?? undefined}
                    target={source.href ? "_blank" : undefined}
                    rel={source.href ? "noopener noreferrer" : undefined}
                    title={source.title}
                  >
                    {n}
                  </a>
                ) : (
                  <span className="citation">{n}</span>
                )}
              </span>
            );
          })}
          ]
        </span>
      );
    } else if (match[4] !== undefined) {
      nodes.push(<code key={`${keyPrefix}-c${i++}`}>{match[4]}</code>);
    }

    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

const UL_RE = /^\s*[-*]\s+/;
const OL_RE = /^\s*\d+[.)]\s+/;
const QUOTE_RE = /^\s*>\s?/;
const HR_RE = /^(-{3,}|\*{3,})$/;
const HEADING_RE = /^(#{2,3})\s+(.*)$/;

export function renderMarkdownLite(text: string, sources: SourceRef[] = []): ReactNode[] {
  const sourcesByIndex = new Map(sources.map((s) => [s.index, s]));

  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: string[][] = [];
  let current: string[] = [];

  for (const line of lines) {
    if (line.trim() === "") {
      if (current.length) {
        blocks.push(current);
        current = [];
      }
    } else {
      current.push(line);
    }
  }
  if (current.length) blocks.push(current);

  return blocks.map((block, blockIndex) => {
    const key = `block-${blockIndex}`;

    if (block.length === 1 && HR_RE.test(block[0].trim())) {
      return <hr key={key} />;
    }

    if (block.every((l) => UL_RE.test(l))) {
      return (
        <ul key={key}>
          {block.map((l, i) => (
            <li key={`${key}-li${i}`}>{renderInline(l.replace(UL_RE, ""), `${key}-${i}`, sourcesByIndex)}</li>
          ))}
        </ul>
      );
    }

    if (block.every((l) => OL_RE.test(l))) {
      return (
        <ol key={key}>
          {block.map((l, i) => (
            <li key={`${key}-li${i}`}>{renderInline(l.replace(OL_RE, ""), `${key}-${i}`, sourcesByIndex)}</li>
          ))}
        </ol>
      );
    }

    if (block.every((l) => QUOTE_RE.test(l))) {
      return (
        <blockquote key={key}>
          {block.map((l, i) => (
            <span key={`${key}-q${i}`}>
              {renderInline(l.replace(QUOTE_RE, ""), `${key}-${i}`, sourcesByIndex)}
              {i < block.length - 1 && <br />}
            </span>
          ))}
        </blockquote>
      );
    }

    const headingMatch = block.length === 1 && block[0].match(HEADING_RE);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = renderInline(headingMatch[2], key, sourcesByIndex);
      return level === 2 ? <h2 key={key}>{content}</h2> : <h3 key={key}>{content}</h3>;
    }

    return (
      <p key={key}>
        {block.map((l, i) => (
          <span key={`${key}-l${i}`}>
            {renderInline(l, `${key}-${i}`, sourcesByIndex)}
            {i < block.length - 1 && <br />}
          </span>
        ))}
      </p>
    );
  });
}

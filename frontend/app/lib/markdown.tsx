import type { ReactNode } from "react";

// Minimal markdown renderer covering exactly the subset generation/app/prompts.py's
// SYSTEM_PROMPT asks the model to use: **bold**, bullet lists, and headings, for
// long-form answers. Deliberately not a general markdown parser (and not pulling in
// a markdown + sanitizer dependency pair) - the output is grounded, system-prompted
// model text, not arbitrary user HTML, so a small safe subset is the right amount of power.

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  // **bold** or `code`
  const pattern = /\*\*(.+?)\*\*|`(.+?)`/g;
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
      nodes.push(<code key={`${keyPrefix}-c${i++}`}>{match[2]}</code>);
    }

    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

export function renderMarkdownLite(text: string): ReactNode[] {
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
    const isList = block.every((l) => /^\s*[-*]\s+/.test(l));

    if (isList) {
      return (
        <ul key={key}>
          {block.map((l, i) => (
            <li key={`${key}-li${i}`}>{renderInline(l.replace(/^\s*[-*]\s+/, ""), `${key}-${i}`)}</li>
          ))}
        </ul>
      );
    }

    const headingMatch = block.length === 1 && block[0].match(/^(#{2,3})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = renderInline(headingMatch[2], key);
      return level === 2 ? <h2 key={key}>{content}</h2> : <h3 key={key}>{content}</h3>;
    }

    return (
      <p key={key}>
        {block.map((l, i) => (
          <span key={`${key}-l${i}`}>
            {renderInline(l, `${key}-${i}`)}
            {i < block.length - 1 && <br />}
          </span>
        ))}
      </p>
    );
  });
}

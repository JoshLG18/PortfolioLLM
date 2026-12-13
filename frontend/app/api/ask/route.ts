import { NextRequest, NextResponse } from "next/server";

import { authHeaders, serviceUrl } from "../../lib/backend";

// search + generation run back to back; give a hosted (serverless) deployment room for both
export const maxDuration = 60;

const SEARCH_TIMEOUT_MS = 30_000;
const GENERATE_TIMEOUT_MS = 60_000; // Gemini generation is the slow step

interface SearchResultItem {
  index: number;
  chunk_id: string;
  source_type: string;
  source_id: string;
  title: string;
  text: string;
  href: string | null;
  score: number;
  fused_score: number;
}

async function fetchJson(url: string, init: RequestInit, timeoutMs: number) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, { ...init, signal: controller.signal });
    const body = await response.json().catch(() => null);
    return { ok: response.ok, status: response.status, body };
  } finally {
    clearTimeout(timer);
  }
}

export async function POST(request: NextRequest) {
  let payload: { query?: unknown; top_k?: unknown; rewrite_query?: unknown };

  try {
    payload = await request.json();
  } catch {
    return NextResponse.json({ error: "invalid_request", detail: "body must be JSON" }, { status: 400 });
  }

  const query = typeof payload.query === "string" ? payload.query.trim() : "";

  if (!query) {
    return NextResponse.json({ error: "invalid_request", detail: "query is required" }, { status: 422 });
  }

  const topK = typeof payload.top_k === "number" ? payload.top_k : undefined;
  const rewriteQuery = payload.rewrite_query === true;

  // 1) Retrieve candidate chunks from the search service.
  let searchResult;
  try {
    searchResult = await fetchJson(
      `${serviceUrl("search")}/search`,
      {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ query, top_k: topK, rewrite_query: rewriteQuery }),
      },
      SEARCH_TIMEOUT_MS
    );
  } catch (e) {
    return NextResponse.json(
      { error: "search_unavailable", detail: `could not reach search service: ${e}` },
      { status: 502 }
    );
  }

  if (!searchResult.ok) {
    // search returns 503 with {error:"index_not_ready", detail} while no index has built yet
    const status = searchResult.status === 503 ? 503 : 502;
    return NextResponse.json(
      searchResult.body ?? { error: "search_failed", detail: `search service returned ${searchResult.status}` },
      { status }
    );
  }

  const results: SearchResultItem[] = searchResult.body?.results ?? [];

  if (results.length === 0) {
    return NextResponse.json({
      query,
      query_used: searchResult.body?.query_used ?? query,
      rewritten: Boolean(searchResult.body?.rewritten),
      answer: null,
      model: null,
      no_results: true,
      sources: [],
      retrieved: [],
    });
  }

  // 2) Generate the answer, grounded in those chunks. generation/app/prompts.py's
  // build_answer_prompt expects sources shaped as {index, title, text}.
  let generateResult;
  try {
    generateResult = await fetchJson(
      `${serviceUrl("generation")}/generate`,
      {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          question: query,
          sources: results.map((r) => ({ index: r.index, title: r.title, text: r.text })),
        }),
      },
      GENERATE_TIMEOUT_MS
    );
  } catch (e) {
    return NextResponse.json(
      { error: "generation_unavailable", detail: `could not reach generation service: ${e}` },
      { status: 502 }
    );
  }

  if (!generateResult.ok) {
    // generation returns 429 with {error:"quota_exceeded", remaining, limit} - pass that
    // shape straight through so the UI can show the exact "resets tomorrow" message.
    const status = generateResult.status === 429 ? 429 : 502;
    return NextResponse.json(
      generateResult.body?.detail ?? generateResult.body ?? { error: "generation_failed" },
      { status }
    );
  }

  // generation/app/prompts.py labels each candidate "[Source {index}]" and the system
  // prompt tells the model to cite inline as "[1], [2]" right next to the claim it
  // supports - so only some of the top_k candidates handed to it typically end up
  // actually cited. Previously every candidate was shown in Sources regardless, AND the
  // list was renumbered 1..N after deduping, which could silently mismatch the "[4]" a
  // reader sees inline against a different row at position 4 in a renumbered list.
  // Extract the indices the model actually used (handles "[1]" and multi-cite "[1, 2]")
  // and keep their original numbers, so Sources always lines up with the inline markers.
  const citedIndices = new Set<number>();
  for (const match of generateResult.body.answer.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
    for (const n of match[1].split(",")) citedIndices.add(parseInt(n, 10));
  }

  // Fall back to every candidate only if the model wrote no bracket citations at all -
  // better to show the full candidate list than to hide Sources entirely. In that
  // fallback case dedupe by source_id, since none of these were deliberately cited and a
  // document contributing several candidate chunks shouldn't look like several sources.
  // When citations ARE present, do NOT dedupe: [1] and [5] can legitimately cite two
  // different chunks of the same document for two different claims, and collapsing them
  // would leave "[5]" in the answer text with no corresponding row to point to.
  let sources;
  if (citedIndices.size > 0) {
    sources = results
      .filter((r) => citedIndices.has(r.index))
      .sort((a, b) => a.index - b.index)
      .map((r) => ({ index: r.index, title: r.title.split(" — chunk")[0], href: r.href, source_id: r.source_id }));
  } else {
    const seenSourceIds = new Set<string>();
    sources = results
      .filter((r) => {
        if (seenSourceIds.has(r.source_id)) return false;
        seenSourceIds.add(r.source_id);
        return true;
      })
      .sort((a, b) => a.index - b.index)
      .map((r) => ({ index: r.index, title: r.title.split(" — chunk")[0], href: r.href, source_id: r.source_id }));
  }

  return NextResponse.json({
    query,
    query_used: searchResult.body?.query_used ?? query,
    rewritten: Boolean(searchResult.body?.rewritten),
    answer: generateResult.body.answer,
    model: generateResult.body.model,
    no_results: false,
    sources,
    retrieved: results,
  });
}

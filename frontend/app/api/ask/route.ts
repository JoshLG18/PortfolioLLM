import { NextRequest, NextResponse } from "next/server";

const SEARCH_SERVICE_URL = process.env.SEARCH_SERVICE_URL ?? "http://search:8000";
const GENERATION_SERVICE_URL = process.env.GENERATION_SERVICE_URL ?? "http://generation:8000";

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
      `${SEARCH_SERVICE_URL}/search`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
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
      `${GENERATION_SERVICE_URL}/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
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

  // Deduplicate sources by source_id for the Sources panel (a document often contributes
  // several chunks), preserving first-seen order - mirrors legacy/app.py:943-962.
  const seenSourceIds = new Set<string>();
  const sources = results
    .filter((r) => {
      if (seenSourceIds.has(r.source_id)) return false;
      seenSourceIds.add(r.source_id);
      return true;
    })
    .map((r, i) => ({ index: i + 1, title: r.title.split(" — chunk")[0], href: r.href, source_id: r.source_id }));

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

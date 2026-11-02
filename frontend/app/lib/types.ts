// Shared response shapes between the backend services (via the /api/* proxy routes)
// and the UI components. Keep these in sync with:
//   - services/search/app/main.py        POST /search response "results" items
//   - services/generation/app/main.py    POST /generate response
//   - services/ingestion/app/main.py     GET /ingest/status, GET /header
//   - services/ingestion/app/header_fetch.py   HeaderFetchResult

export interface RetrievedChunk {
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

export interface SourceRef {
  index: number;
  title: string;
  href: string | null;
  source_id: string;
}

export interface AskSuccess {
  query: string;
  query_used: string;
  rewritten: boolean;
  answer: string;
  model: string;
  no_results: false;
  sources: SourceRef[];
  retrieved: RetrievedChunk[];
}

export interface AskNoResults {
  query: string;
  query_used: string;
  rewritten: boolean;
  answer: null;
  model: null;
  no_results: true;
  sources: [];
  retrieved: [];
}

export type AskResponse = AskSuccess | AskNoResults;

export interface QuotaData {
  remaining: number;
  limit: number;
  resets_at: string;
}

export interface HeaderCta {
  label: string;
  href: string;
}

export interface HeaderData {
  name: string;
  eyebrow: string;
  role: string;
  photo_url: string | null;
  ctas: HeaderCta[];
  stats: Record<string, number>;
  source_url: string;
  fetched_at: string;
  stale: boolean;
}

// One turn in the chat thread. An assistant message starts "loading" the moment its
// paired user message is sent, and is updated in place once /api/ask resolves - there is
// no separate "pending answer" slot, the thread itself is the single source of truth.
export type MessageStatus = "loading" | "done" | "no_results" | "quota_exceeded" | "error";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text?: string;
  status?: MessageStatus; // assistant only
  detail?: string; // error detail, when status === "error"
  limit?: number; // when status === "quota_exceeded"
  sources?: SourceRef[];
}

// Fixed now that the settings panel is gone - these matched legacy's defaults.
export const TOP_K = 6;
export const REWRITE_QUERY = false;

// Shared response shapes between the backend services (via the /api/* proxy routes)
// and the UI components. Keep these in sync with:
//   - services/search/app/main.py        POST /search response "results" items
//   - services/generation/app/main.py    POST /generate response
//   - services/ingestion/app/main.py     GET /ingest/status, GET /header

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

export interface AskError {
  error: string;
  detail?: string;
  remaining?: number;
  limit?: number;
}

export interface QuotaData {
  remaining: number;
  limit: number;
  resets_at: string;
}

export interface IngestStatus {
  state: 'idle' | 'building' | 'error';
  index_id: string | null;
  corpus_hash: string | null;
  built_at: string | null;
  chunk_count: number | null;
  building: boolean;
  has_index: boolean;
  last_rebuild_outcome: string | null;
  last_error: string | null;
}

export interface HeaderData {
  html: string;
  css: string;
  bio_text: string;
  stats: Record<string, number>;
  source_url: string;
  fetched_at: string;
  stale: boolean;
}

export interface AskSettings {
  topK: number;
  showChunks: boolean;
  showScores: boolean;
  rewriteQuery: boolean;
}

export const DEFAULT_SETTINGS: AskSettings = {
  topK: 6,
  showChunks: false,
  showScores: false,
  rewriteQuery: false,
};

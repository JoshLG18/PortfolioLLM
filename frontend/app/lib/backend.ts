// Resolves where each backend service lives and how to authenticate to it.
//
// Local / docker-compose: BACKEND_URL is unset, so each route talks to its own service directly.
// Hosted (Vercel + a Space): set BACKEND_URL to the gateway's public URL and BACKEND_API_KEY to its
// shared secret. The gateway mirrors the service paths, so every route works unchanged.

const BACKEND_URL = process.env.BACKEND_URL?.replace(/\/+$/, "");

export type ServiceName = "ingestion" | "search" | "generation";

const DIRECT_URLS: Record<ServiceName, string> = {
  ingestion: process.env.INGESTION_SERVICE_URL ?? "http://ingestion:8000",
  search: process.env.SEARCH_SERVICE_URL ?? "http://search:8000",
  generation: process.env.GENERATION_SERVICE_URL ?? "http://generation:8000",
};

export function serviceUrl(service: ServiceName): string {
  return BACKEND_URL ?? DIRECT_URLS[service];
}

export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const key = process.env.BACKEND_API_KEY;
  return key ? { ...extra, "X-API-Key": key } : extra;
}

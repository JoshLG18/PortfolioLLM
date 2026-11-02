import { NextResponse } from "next/server";

const INGESTION_SERVICE_URL = process.env.INGESTION_SERVICE_URL ?? "http://ingestion:8000";

export async function GET() {
  try {
    const response = await fetch(`${INGESTION_SERVICE_URL}/ingest/status`, { cache: "no-store" });
    const body = await response.json().catch(() => null);

    return NextResponse.json(body, { status: response.status });
  } catch (e) {
    return NextResponse.json(
      { error: "ingestion_unavailable", detail: `could not reach ingestion service: ${e}` },
      { status: 502 }
    );
  }
}

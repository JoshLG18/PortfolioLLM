import { NextResponse } from "next/server";

const INGESTION_SERVICE_URL = process.env.INGESTION_SERVICE_URL ?? "http://ingestion:8000";

export async function GET() {
  try {
    const response = await fetch(`${INGESTION_SERVICE_URL}/header`, { cache: "no-store" });
    const body = await response.json().catch(() => null);

    // ingestion's /header currently returns 501 (header_fetch.py is unimplemented) - pass
    // that straight through rather than masking it. Header.tsx falls back to a static
    // hero when this isn't a 200, and will pick up real data automatically once
    // header_fetch.py lands with no change needed here.
    return NextResponse.json(body, { status: response.status });
  } catch (e) {
    return NextResponse.json(
      { error: "ingestion_unavailable", detail: `could not reach ingestion service: ${e}` },
      { status: 502 }
    );
  }
}

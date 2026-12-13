import { NextResponse } from "next/server";

import { authHeaders, serviceUrl } from "../../lib/backend";

export async function GET() {
  try {
    const response = await fetch(`${serviceUrl("ingestion")}/ingest/status`, { cache: "no-store", headers: authHeaders() });
    const body = await response.json().catch(() => null);

    return NextResponse.json(body, { status: response.status });
  } catch (e) {
    return NextResponse.json(
      { error: "ingestion_unavailable", detail: `could not reach ingestion service: ${e}` },
      { status: 502 }
    );
  }
}

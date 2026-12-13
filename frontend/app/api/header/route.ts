import { NextResponse } from "next/server";

import { authHeaders, serviceUrl } from "../../lib/backend";

export async function GET() {
  try {
    const response = await fetch(`${serviceUrl("ingestion")}/header`, { cache: "no-store", headers: authHeaders() });
    const body = await response.json().catch(() => null);

    // Pass the upstream status straight through; the UI falls back to a static hero on non-200.
    return NextResponse.json(body, { status: response.status });
  } catch (e) {
    return NextResponse.json(
      { error: "ingestion_unavailable", detail: `could not reach ingestion service: ${e}` },
      { status: 502 }
    );
  }
}

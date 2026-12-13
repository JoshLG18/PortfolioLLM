import { NextResponse } from "next/server";

import { authHeaders, serviceUrl } from "../../lib/backend";

export async function GET() {
  try {
    const response = await fetch(`${serviceUrl("generation")}/quota`, { cache: "no-store", headers: authHeaders() });
    const body = await response.json().catch(() => null);

    return NextResponse.json(body, { status: response.status });
  } catch (e) {
    return NextResponse.json(
      { error: "generation_unavailable", detail: `could not reach generation service: ${e}` },
      { status: 502 }
    );
  }
}

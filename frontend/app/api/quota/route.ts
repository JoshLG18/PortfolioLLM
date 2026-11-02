import { NextResponse } from "next/server";

const GENERATION_SERVICE_URL = process.env.GENERATION_SERVICE_URL ?? "http://generation:8000";

export async function GET() {
  try {
    const response = await fetch(`${GENERATION_SERVICE_URL}/quota`, { cache: "no-store" });
    const body = await response.json().catch(() => null);

    return NextResponse.json(body, { status: response.status });
  } catch (e) {
    return NextResponse.json(
      { error: "generation_unavailable", detail: `could not reach generation service: ${e}` },
      { status: 502 }
    );
  }
}

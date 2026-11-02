"use client";

import { useEffect, useState } from "react";
import type { QuotaData } from "../lib/types";

// refreshKey: bump this (e.g. after every /api/ask completion) to force a refetch -
// the quota changes server-side as a side effect of generation, not of anything this
// component does itself.
export default function QuotaBadge({ refreshKey = 0 }: { refreshKey?: number }) {
  const [quota, setQuota] = useState<QuotaData | null>(null);

  useEffect(() => {
    let cancelled = false;

    fetch("/api/quota")
      .then((res) => (res.ok ? res.json() : null))
      .then((body: QuotaData | null) => {
        if (!cancelled) setQuota(body);
      })
      .catch(() => {
        if (!cancelled) setQuota(null);
      });

    return () => {
      cancelled = true;
    };
  }, [refreshKey]);

  return (
    <div>
      <div className="sb-heading">◈ Daily Quota</div>
      {quota ? (
        <QuotaBar remaining={quota.remaining} limit={quota.limit} />
      ) : (
        <span style={{ fontSize: ".82rem", color: "var(--muted)" }}>Unavailable</span>
      )}
    </div>
  );
}

function QuotaBar({ remaining, limit }: { remaining: number; limit: number }) {
  const pct = limit > 0 ? Math.round((remaining / limit) * 100) : 0;
  const low = pct <= 30;

  return (
    <>
      <div className="quota-label">Remaining today</div>
      <div className="quota-value" style={{ color: low ? "var(--red)" : "var(--gold)" }}>
        {remaining} <span className="of">/ {limit}</span>
      </div>
      <div className="quota-track">
        <div className={`quota-fill${low ? " low" : ""}`} style={{ width: `${pct}%` }} />
      </div>
    </>
  );
}

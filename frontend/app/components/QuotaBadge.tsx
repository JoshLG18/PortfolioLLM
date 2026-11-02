"use client";

import { useEffect, useState } from "react";
import type { QuotaData } from "../lib/types";

// Small pill shown in the chat header. refreshKey: bump this (e.g. after every /api/ask
// completion) to force a refetch - the quota changes server-side as a side effect of
// generation, not of anything this component does itself.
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

  if (!quota) return null;

  const low = quota.limit > 0 && quota.remaining / quota.limit <= 0.3;

  return (
    <div className="quota-pill">
      <span className={`quota-dot${low ? " low" : ""}`} />
      {quota.remaining}/{quota.limit} today
    </div>
  );
}

"use client";

import { useEffect, useState } from "react";
import type { HeaderData } from "../lib/types";

// Static fallback, ported from legacy/app.py:510-536. Used until ingestion's
// header_fetch.py is implemented (GET /api/header currently proxies a 501) and
// whenever the ingestion service is unreachable - this keeps the page useful
// rather than blank. Once header_fetch.py lands, the fetched bio/stats below
// take over automatically with no change needed here.
const FALLBACK = {
  eyebrow: "MSc Data Science · University of Exeter",
  name: "Josh Le Grice",
  bio: "Data Engineer and Software Engineer specializing in scalable financial systems, Python, and C++.",
  projectsUrl: "https://joshlg18.github.io/PortfolioWebsite/",
  stats: [
    { k: "13", t: "Projects" },
    { k: "4", t: "Featured" },
  ],
};

export default function Header() {
  const [data, setData] = useState<HeaderData | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;

    fetch("/api/header")
      .then((res) => (res.ok ? res.json() : null))
      .then((body: HeaderData | null) => {
        if (!cancelled) setData(body);
      })
      .catch(() => {
        if (!cancelled) setData(null);
      })
      .finally(() => {
        if (!cancelled) setLoaded(true);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Avoid a flash from fallback -> fetched content once the request resolves quickly.
  if (!loaded) {
    return <div className="hero" aria-hidden="true" style={{ visibility: "hidden" }} />;
  }

  if (data) {
    return (
      <header
        className="hero"
        // Scraped from the portfolio website repo (see services/ingestion/app/header_fetch.py)
        dangerouslySetInnerHTML={{ __html: data.html }}
      />
    );
  }

  return (
    <header className="hero">
      <div className="hero-photo-placeholder">JLG</div>
      <div className="hero-body">
        <div className="hero-eyebrow">{FALLBACK.eyebrow}</div>
        <div className="hero-name">{FALLBACK.name}</div>
        <p className="hero-sub">{FALLBACK.bio}</p>
        <div style={{ marginBottom: 14 }}>
          <a className="hero-btn outline" href={FALLBACK.projectsUrl} target="_blank" rel="noopener noreferrer">
            View Projects ↗
          </a>
        </div>
        <div className="statbar">
          {FALLBACK.stats.map((s) => (
            <div className="stat" key={s.t}>
              <div className="k">{s.k}</div>
              <div className="t">{s.t}</div>
            </div>
          ))}
        </div>
      </div>
    </header>
  );
}

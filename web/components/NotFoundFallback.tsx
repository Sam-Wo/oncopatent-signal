"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import PatentView from "./PatentView";

/**
 * Static hosting fallback: when only a subset of patent pages was pre-rendered
 * (STATIC_PATENT_PAGES), the host serves 404.html for the others. If the URL is a
 * patent URL we render the patent page client-side from families/{id}.json.
 */
export default function NotFoundFallback() {
  const [id, setId] = useState<string | null | undefined>(undefined);
  useEffect(() => {
    const m = window.location.pathname.match(/\/patent\/([^/]+)\/?$/);
    setId(m ? decodeURIComponent(m[1]) : null);
  }, []);
  if (id === undefined) return null;
  if (id) return <PatentView id={id} />;
  return (
    <div className="page">
      <div className="state">
        <h1 style={{ marginBottom: 8 }}>Page not found</h1>
        <p className="ink2">
          This page is not part of the current export. <Link href="/">Back to the landscape</Link>
        </p>
      </div>
    </div>
  );
}

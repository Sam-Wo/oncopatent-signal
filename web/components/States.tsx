"use client";

import { DATA_MODE, API_URL } from "@/lib/data";

export function Loading({ label = "Loading…", height = 240 }: { label?: string; height?: number }) {
  return (
    <div style={{ height, display: "flex", flexDirection: "column", gap: 10, padding: 20 }} aria-busy="true">
      <span className="sr-only">{label}</span>
      <div className="skeleton" style={{ height: 18, width: "40%" }} />
      <div className="skeleton" style={{ height: 12, width: "70%" }} />
      <div className="skeleton" style={{ flex: 1, width: "100%" }} />
    </div>
  );
}

export function ErrorState({ error }: { error: Error }) {
  const status = (error as Error & { status?: number }).status;
  return (
    <div className="state error" role="alert">
      <p style={{ fontWeight: 600, marginBottom: 6 }}>{status === 404 ? "Not found" : "Could not load data"}</p>
      <p className="small" style={{ color: "var(--ink-2)" }}>
        {error.message}
      </p>
      {DATA_MODE === "api" && status !== 404 && (
        <p className="small muted" style={{ marginTop: 10 }}>
          Data mode <code>api</code> · expecting the backend at <code>{API_URL}</code>
        </p>
      )}
      {DATA_MODE === "static" && status !== 404 && (
        <p className="small muted" style={{ marginTop: 10 }}>
          Data mode <code>static</code> · run the export with <code>--set export.copy_to_web=true</code>
        </p>
      )}
    </div>
  );
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <div className="state muted">{children}</div>;
}

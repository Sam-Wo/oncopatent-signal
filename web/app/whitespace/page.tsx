"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { GrowthScatter, type ScatterPoint } from "@/components/charts";
import { useMeta } from "@/components/MetaContext";
import { Empty, ErrorState, Loading } from "@/components/States";
import { modalityColor, rgbaCss, seqColor } from "@/lib/colors";
import { getWhitespace } from "@/lib/data";
import { fmtCompact, fmtInt, fmtNum, fmtSignedPct, modalityShort } from "@/lib/format";
import type { WhitespaceRow } from "@/lib/types";
import { useAsync } from "@/lib/useAsync";

type Level = "topic" | "pair";
type SortKey = "whitespace_score" | "pub_growth" | "patent_growth" | "n_pubs_recent" | "n_patents_recent";

export default function WhitespacePage() {
  const ws = useAsync(getWhitespace, []);
  const { meta } = useMeta();
  const [level, setLevel] = useState<Level>("topic");
  const [sort, setSort] = useState<SortKey>("whitespace_score");
  const [selected, setSelected] = useState<string | null>(null);

  const rows = useMemo(() => {
    const r = (ws.data?.rows ?? []).filter((x) => (level === "topic" ? x.modality === null : x.modality !== null));
    return [...r].sort((a, b) => (b[sort] ?? -1e9) - (a[sort] ?? -1e9));
  }, [ws.data, level, sort]);
  const hasPairs = (ws.data?.rows ?? []).some((r) => r.modality !== null);
  const key = (r: WhitespaceRow) => `${r.topic}|${r.modality ?? ""}`;
  const maxScore = Math.max(1e-6, ...rows.map((r) => Math.abs(r.whitespace_score ?? 0)));

  const points: ScatterPoint[] = useMemo(() => {
    const maxPubs = Math.max(1, ...rows.map((r) => r.n_pubs_recent ?? 0));
    const top = new Set(rows.slice(0, 6).map(key));
    return rows
      .filter((r) => r.patent_growth !== null && r.pub_growth !== null)
      .map((r) => ({
        key: key(r),
        x: r.patent_growth!,
        y: r.pub_growth!,
        r: 4 + 10 * Math.sqrt((r.n_pubs_recent ?? 0) / maxPubs),
        color:
          level === "pair"
            ? modalityColor(r.modality)
            : rgbaCss(seqColor(0.25 + 0.75 * Math.max(0, (r.whitespace_score ?? 0) / maxScore))),
        label: level === "pair" ? `${r.topic_label} · ${modalityShort(r.modality)}` : r.topic_label,
        emphasis: top.has(key(r)),
        tip: (
          <div>
            <b>{r.topic_label}</b> {r.topic_label !== r.topic && <span className="muted mono">{r.topic}</span>}
            {r.modality && <> · {r.modality_label}</>}
            <div className="small" style={{ marginTop: 4 }}>
              Patents {fmtInt(r.n_patents_prev)} → {fmtInt(r.n_patents_recent)} ({fmtSignedPct(r.patent_growth)})
            </div>
            <div className="small">
              Publications {fmtCompact(r.n_pubs_prev)} → {fmtCompact(r.n_pubs_recent)} ({fmtSignedPct(r.pub_growth)})
            </div>
            <div className="small">
              White-space score <b>{fmtNum(r.whitespace_score, 2)}</b>
            </div>
          </div>
        ),
      }));
  }, [rows, level, maxScore]);

  const recent = ws.data?.recent_years ?? meta?.whitespace_recent_years ?? 5;
  const source = Array.isArray(ws.data?.source) ? ws.data?.source.join(", ") : ws.data?.source;

  const th = (k: SortKey, label: string) => (
    <th className="num sortable" onClick={() => setSort(k)} aria-sort={sort === k ? "descending" : "none"}>
      {label}
      {sort === k ? " ↓" : ""}
    </th>
  );

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Opportunity scan</div>
          <h1>White space</h1>
          <p>
            Where is science moving faster than patenting? Each point compares growth in oncology patent families with growth
            in publications for a target over the last {recent} years versus the {recent} before. Points above the diagonal
            have literature outpacing patents.
          </p>
        </div>
        {hasPairs && (
          <div className="segmented" role="group" aria-label="Granularity">
            <button aria-pressed={level === "topic"} onClick={() => setLevel("topic")}>
              By target
            </button>
            <button aria-pressed={level === "pair"} onClick={() => setLevel("pair")}>
              Target × modality
            </button>
          </div>
        )}
      </div>

      {ws.error ? (
        <ErrorState error={ws.error} />
      ) : !ws.data ? (
        <Loading height={480} />
      ) : !ws.data.available || rows.length === 0 ? (
        <Empty>White-space analysis is not available for this dataset (stretch goal: needs literature counts).</Empty>
      ) : (
        <>
          <section className="card card-pad">
            <GrowthScatter
              points={points}
              xLabel={`Patent family growth (last ${recent} yrs vs previous ${recent})`}
              yLabel="Publication growth"
              selected={selected}
              onSelect={(k) => setSelected((s) => (s === k ? null : k))}
            />
            <p className="tiny muted" style={{ marginTop: 8 }}>
              Point area ∝ recent publications. Growth clipped to [−100%, +400%] for display. Literature source:{" "}
              {source === "synthetic" ? "synthetic stand-in counts" : source ?? "–"}.
            </p>
          </section>

          <section className="card section">
            <div className="table-wrap" style={{ maxHeight: 560 }}>
              <table className="data">
                <thead>
                  <tr>
                    <th>Target</th>
                    {level === "pair" && <th>Modality</th>}
                    {th("n_patents_recent", "Patents (recent)")}
                    {th("patent_growth", "Patent growth")}
                    {th("n_pubs_recent", "Pubs (recent)")}
                    {th("pub_growth", "Pub growth")}
                    <th className="sortable" onClick={() => setSort("whitespace_score")}>
                      White-space score{sort === "whitespace_score" ? " ↓" : ""}
                    </th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr
                      key={key(r)}
                      onClick={() => setSelected((s) => (s === key(r) ? null : key(r)))}
                      style={{ cursor: "pointer", background: selected === key(r) ? "var(--accent-soft)" : undefined }}
                    >
                      <td>
                        <b>{r.topic_label}</b> {r.topic_label !== r.topic && <span className="muted mono tiny">{r.topic}</span>}
                      </td>
                      {level === "pair" && (
                        <td className="nowrap">
                          <span className="chip">
                            <span className="sw" style={{ background: modalityColor(r.modality) }} />
                            {modalityShort(r.modality)}
                          </span>
                        </td>
                      )}
                      <td className="num">
                        {fmtInt(r.n_patents_prev)} → {fmtInt(r.n_patents_recent)}
                      </td>
                      <td className="num">{fmtSignedPct(r.patent_growth)}</td>
                      <td className="num">
                        {fmtCompact(r.n_pubs_prev)} → {fmtCompact(r.n_pubs_recent)}
                      </td>
                      <td className="num">{fmtSignedPct(r.pub_growth)}</td>
                      <td style={{ minWidth: 150 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <div style={{ flex: 1, height: 8, background: "var(--surface-3)", borderRadius: 4, overflow: "hidden" }}>
                            <div
                              style={{
                                width: `${(Math.max(0, r.whitespace_score ?? 0) / maxScore) * 100}%`,
                                height: "100%",
                                background: "var(--accent)",
                                borderRadius: "0 4px 4px 0",
                              }}
                            />
                          </div>
                          <span className="num small" style={{ width: 40, textAlign: "right" }}>
                            {fmtNum(r.whitespace_score, 2)}
                          </span>
                        </div>
                      </td>
                      <td className="nowrap">
                        <Link href={`/?q=${encodeURIComponent(r.topic)}${r.modality ? `&modality=${r.modality}` : ""}`} onClick={(e) => e.stopPropagation()}>
                          map →
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}

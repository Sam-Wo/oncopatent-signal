"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { Sparkline } from "@/components/charts";
import { useMeta } from "@/components/MetaContext";
import { ScoreCell } from "@/components/PatentView";
import { Empty, ErrorState, Loading } from "@/components/States";
import { clusterColor, modalityColor } from "@/lib/colors";
import { getEmerging } from "@/lib/data";
import { fmtInt, fmtNum, fmtPct, fmtSignedPct, modalityShort } from "@/lib/format";
import type { Cluster } from "@/lib/types";
import { useAsync } from "@/lib/useAsync";

type SortKey = "emergence" | "forecast" | "size" | "growth";

export default function EmergingPage() {
  const em = useAsync(getEmerging, []);
  const { meta } = useMeta();
  const [sort, setSort] = useState<SortKey>("emergence");
  const [therapeuticOnly, setTherapeuticOnly] = useState(true);

  const data = em.data;
  const recentYears = data?.recent_years ?? meta?.emergence_recent_years ?? 4;
  const lastYear = useMemo(() => {
    if (!data?.years) return null;
    const asOf = meta ? Number(meta.as_of.slice(0, 4)) - 1 : data.years[1];
    return Math.min(asOf, data.years[1]);
  }, [data, meta]);
  const recentFrom = lastYear !== null ? lastYear - recentYears + 1 : null;

  const hasScope = (data?.clusters ?? []).some((x) => x.scope);
  const nHidden = (data?.clusters ?? []).filter((x) => x.scope === "non_therapeutic").length;
  const rows = useMemo(() => {
    const c = (data?.clusters ?? []).filter((x) => !therapeuticOnly || x.scope !== "non_therapeutic");
    const key = (x: Cluster) =>
      sort === "emergence" ? x.emergence_score ?? -1e9 : sort === "forecast" ? x.forecast_citation_score ?? -1e9 : sort === "growth" ? x.growth_rate ?? -1e9 : x.size;
    return c.sort((a, b) => key(b) - key(a));
  }, [data, sort, therapeuticOnly]);
  const maxEm = Math.max(1e-6, ...rows.map((r) => Math.abs(r.emergence_score ?? 0)));
  const hasForecast = rows.some((r) => r.forecast_citation_score !== null);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Landscape dynamics</div>
          <h1>Emerging fields</h1>
          <p>
            Clusters ranked by emergence: how fast their filing rate grew over the last {recentYears} complete priority years
            against the {recentYears} years before, weighted by cluster size.
            {data?.gnn_available && " The citation forecast comes from the GNN trained on the citation graph."}
          </p>
          {hasScope && (
            <label className="small" style={{ display: "inline-flex", gap: 6, alignItems: "center", cursor: "pointer", marginTop: 6 }}>
              <input type="checkbox" checked={therapeuticOnly} onChange={(e) => setTherapeuticOnly(e.target.checked)} />
              Therapeutic clusters only (hides {nHidden} device, imaging, diagnostics and food clusters)
            </label>
          )}
        </div>
        <div className="segmented" role="group" aria-label="Sort clusters by">
          {(
            [
              ["emergence", "Emergence"],
              ["growth", "Growth"],
              ["forecast", "Forecast"],
              ["size", "Size"],
            ] as [SortKey, string][]
          )
            .filter(([k]) => k !== "forecast" || hasForecast)
            .map(([k, l]) => (
              <button key={k} aria-pressed={sort === k} onClick={() => setSort(k)}>
                {l}
              </button>
            ))}
        </div>
      </div>

      {em.error ? (
        <ErrorState error={em.error} />
      ) : !data ? (
        <Loading height={480} />
      ) : !data.clusters.length ? (
        <Empty>No clusters available. Run the landscape stage.</Empty>
      ) : (
        <>
          <div className="kpis">
            {rows.slice(0, 4).map((c, i) => (
              <Link key={c.cluster_id} href={`/?cluster=${c.cluster_id}`} className="card kpi" style={{ color: "inherit", textDecoration: "none" }}>
                <div className="label" style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <span className="score-dot" style={{ background: clusterColor(c.cluster_id) }} />#{i + 1} by {sort}
                </div>
                <div style={{ fontWeight: 620, fontSize: 14.5, lineHeight: 1.3, marginTop: 4, minHeight: 38 }}>{c.label}</div>
                <Sparkline data={c.yearly_counts} years={data.years} recentFrom={recentFrom} width={220} height={44} fluid />
                <div className="sub">
                  {fmtSignedPct(c.growth_rate)} recent growth · {fmtInt(c.size)} families
                </div>
              </Link>
            ))}
          </div>

          <section className="card section">
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th className="num">Rank</th>
                    <th>Cluster</th>
                    <th className="num">Families</th>
                    <th>
                      Filings per year{" "}
                      <span style={{ textTransform: "none", letterSpacing: 0, fontWeight: 450 }}>
                        ({data.years?.[0]}–{data.years?.[1]}, shaded = recent)
                      </span>
                    </th>
                    <th className="num">Growth</th>
                    <th>Emergence</th>
                    {hasForecast && <th>Citation forecast</th>}
                    <th className="num">Mean score</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((c) => (
                    <tr key={c.cluster_id}>
                      <td className="num muted">{c.emergence_rank ?? "–"}</td>
                      <td style={{ minWidth: 240 }}>
                        <Link href={`/?cluster=${c.cluster_id}`} style={{ color: "var(--ink)", fontWeight: 560 }}>
                          <span className="score-dot" style={{ display: "inline-block", background: clusterColor(c.cluster_id), marginRight: 7 }} />
                          {c.label}
                        </Link>
                        {c.scope && c.scope !== "therapeutic" && (
                          <span className="chip" style={{ marginLeft: 6 }} title={`${fmtPct(c.therapeutic_share ?? null)} of families have a target or drug modality`}>
                            {c.scope === "mixed" ? "platform / diagnostic" : "non-therapeutic"}
                          </span>
                        )}
                        <div className="chips" style={{ marginTop: 5 }}>
                          {c.top_targets.slice(0, 3).map((t) => (
                            <span key={t.symbol} className="chip">
                              {t.label}
                            </span>
                          ))}
                          {c.top_modalities.slice(0, 2).map((m) => (
                            <span key={m.key} className="chip">
                              <span className="sw" style={{ background: modalityColor(m.key) }} />
                              {modalityShort(m.key)}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="num">{fmtInt(c.size)}</td>
                      <td>
                        <Sparkline data={c.yearly_counts} years={data.years} recentFrom={recentFrom} />
                      </td>
                      <td className="num" style={{ color: (c.growth_rate ?? 0) > 0 ? "var(--good)" : "var(--ink-2)" }}>
                        {fmtSignedPct(c.growth_rate)}
                      </td>
                      <td style={{ minWidth: 150 }}>
                        <MiniBar value={c.emergence_score ?? 0} max={maxEm} label={fmtNum(c.emergence_score, 2)} />
                      </td>
                      {hasForecast && (
                        <td style={{ minWidth: 140 }}>
                          {c.forecast_citation_score !== null ? (
                            <MiniBar value={c.forecast_citation_score} max={1} label={fmtNum(c.forecast_citation_score, 2)} color="#6250d6" />
                          ) : (
                            <span className="muted">–</span>
                          )}
                        </td>
                      )}
                      <td className="num">
                        <ScoreCell score={c.mean_score} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {data.top_forecast_families.length > 0 && (
            <section className="card section">
              <div className="card-head">
                <h2>Families the citation graph expects to be cited most</h2>
                <p>GNN forecast: expected new citations over the next 3 years{data.gnn_split_year ? ` (fitted on citations up to ${data.gnn_split_year})` : ""}</p>
              </div>
              <div className="card-body table-wrap">
                <table className="data">
                  <thead>
                    <tr>
                      <th>Family</th>
                      <th>Assignee</th>
                      <th className="num">Year</th>
                      <th>Modality</th>
                      <th className="num">Forecast pct.</th>
                      <th className="num">Dev. score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.top_forecast_families.map((f) => (
                      <tr key={f.family_id}>
                        <td className="title-cell">
                          <Link href={`/patent/${encodeURIComponent(f.family_id)}`}>{f.title}</Link>
                        </td>
                        <td className="nowrap">{f.assignee}</td>
                        <td className="num">{f.year}</td>
                        <td className="nowrap">
                          <span className="chip">
                            <span className="sw" style={{ background: modalityColor(f.modality) }} />
                            {modalityShort(f.modality)}
                          </span>
                        </td>
                        <td className="num">{fmtPct(f.forecast_pct, 1)}</td>
                        <td className="num">
                          <ScoreCell score={f.score} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}

function MiniBar({ value, max, label, color = "var(--accent)" }: { value: number; max: number; label: string; color?: string }) {
  const w = Math.max(0, value) / max;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ flex: 1, height: 8, background: "var(--surface-3)", borderRadius: 4, overflow: "hidden", minWidth: 70 }}>
        <div style={{ width: `${w * 100}%`, height: "100%", background: value < 0 ? "var(--border-strong)" : color, borderRadius: "0 4px 4px 0" }} />
      </div>
      <span className="num small ink2" style={{ width: 40, textAlign: "right" }}>
        {label}
      </span>
    </div>
  );
}

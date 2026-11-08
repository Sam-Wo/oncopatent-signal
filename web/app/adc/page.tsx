"use client";

import Link from "next/link";
import { BarList, Heatmap, StackedColumns } from "@/components/charts";
import MapExplorer from "@/components/MapExplorer";
import { ScoreCell } from "@/components/PatentView";
import { Empty, ErrorState, Loading } from "@/components/States";
import { clusterColor } from "@/lib/colors";
import { getAdc } from "@/lib/data";
import { fmtInt, fmtPct, fmtSignedPct } from "@/lib/format";
import { useAsync } from "@/lib/useAsync";

export default function AdcPage() {
  const adc = useAsync(getAdc, []);
  const a = adc.data;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Showcase</div>
          <h1>Antibody-drug conjugates</h1>
          <p>
            A preset view of the ADC slice of the landscape: which payloads and linkers are paired with which targets, how
            payload choice has shifted over time, and which ADC families the model rates most likely to reach the clinic.
          </p>
        </div>
        <Link className="btn" href="/?modality=adc">
          Open ADCs on the full map →
        </Link>
      </div>

      {adc.error ? (
        <ErrorState error={adc.error} />
      ) : !a ? (
        <Loading height={480} />
      ) : !a.available ? (
        <Empty>No ADC families in this dataset.</Empty>
      ) : (
        <>
          <div className="kpis">
            <div className="card kpi">
              <div className="label">ADC families</div>
              <div className="value num">{fmtInt(a.n_adc)}</div>
              <div className="sub">{fmtPct(a.share, 1)} of all oncology families</div>
            </div>
            <div className="card kpi">
              <div className="label">With a linked trial in window</div>
              <div className="value num">{fmtInt(a.n_with_trial)}</div>
              <div className="sub">Tier 2 ground-truth label</div>
            </div>
            <div className="card kpi">
              <div className="label">Mean development score</div>
              <div className="value num">{fmtPct(a.mean_score, 1)}</div>
              <div className="sub">
                vs {fmtPct(a.mean_score_all, 1)} across all modalities
                {a.mean_score != null && a.mean_score_all != null && a.mean_score_all > 0 && (
                  <> ({fmtSignedPct(a.mean_score / a.mean_score_all - 1)})</>
                )}
              </div>
            </div>
            <div className="card kpi">
              <div className="label">Most common payload</div>
              <div className="value" style={{ fontSize: 22 }}>
                {a.payloads?.[0]?.name ?? "–"}
              </div>
              <div className="sub">
                {fmtInt(a.payloads?.[0]?.n)} families · linker {a.linkers?.[0]?.name ?? "–"}
              </div>
            </div>
          </div>

          {a.payload_target && a.payload_target.rows.length > 0 && (
            <section className="card section">
              <div className="card-head">
                <h2>Payload × target</h2>
                <p>Number of ADC families per payload class and target antigen</p>
              </div>
              <div className="card-body">
                <Heatmap
                  rows={a.payload_target.rows}
                  cols={a.payload_target.cols}
                  colLabels={a.payload_target.col_labels}
                  values={a.payload_target.values}
                  rowTitle="Payload"
                  colTitle="Target"
                />
              </div>
            </section>
          )}

          <div className="grid-2 section">
            <section className="card">
              <div className="card-head">
                <h2>Payloads</h2>
                <p>families · first priority year</p>
              </div>
              <div className="card-body">
                <BarList
                  rows={(a.payloads ?? []).map((p) => ({
                    label: (
                      <>
                        {p.name} <span className="muted tiny">since {p.first_year}</span>
                      </>
                    ),
                    value: p.n,
                    title: `${p.name}: ${p.n} families, mean score ${fmtPct(p.mean_score)}`,
                  }))}
                />
              </div>
            </section>
            <section className="card">
              <div className="card-head">
                <h2>Linkers</h2>
                <p>families</p>
              </div>
              <div className="card-body">
                <BarList
                  color="#1baf7a"
                  rows={(a.linkers ?? []).map((p) => ({
                    label: p.name,
                    value: p.n,
                    title: `${p.name}: ${p.n} families, mean score ${fmtPct(p.mean_score)}`,
                  }))}
                />
                {a.linker_payload && a.linker_payload.rows.length > 0 && (
                  <div style={{ marginTop: 18 }}>
                    <div className="eyebrow">Linker × payload</div>
                    <Heatmap
                      rows={a.linker_payload.rows}
                      cols={a.linker_payload.cols}
                      values={a.linker_payload.values}
                      rowTitle="Linker"
                      colTitle="Payload"
                    />
                  </div>
                )}
              </div>
            </section>
          </div>

          {a.by_year && a.by_year.length > 0 && a.payload_order && (
            <section className="card section">
              <div className="card-head">
                <h2>ADC filings by priority year</h2>
                <p>stacked by payload (top {a.payload_order.length - 1} + other)</p>
              </div>
              <div className="card-body">
                <StackedColumns data={a.by_year.map((d) => ({ year: d.year, values: d.by_payload }))} keys={a.payload_order} />
              </div>
            </section>
          )}

          <div className="grid-main-side section">
            <section className="card">
              <div className="card-head">
                <h2>Top ADC families by development score</h2>
                <p>top {a.top_families?.length}</p>
              </div>
              <div className="card-body table-wrap" style={{ maxHeight: 520 }}>
                <table className="data">
                  <thead>
                    <tr>
                      <th>Family</th>
                      <th>Target</th>
                      <th>Payload / linker</th>
                      <th className="num">Year</th>
                      <th className="num">Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(a.top_families ?? []).map((f) => (
                      <tr key={f.family_id}>
                        <td className="title-cell">
                          <Link href={`/patent/${encodeURIComponent(f.family_id)}`}>{f.title}</Link>
                          <div className="tiny muted">{f.assignee}</div>
                        </td>
                        <td className="nowrap">{f.top_target ?? "–"}</td>
                        <td className="small">
                          {f.payload ?? "–"}
                          <div className="tiny muted">{f.linker ?? "linker n/d"}</div>
                        </td>
                        <td className="num">{f.year}</td>
                        <td className="num">
                          <ScoreCell score={f.score} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
            <section className="card">
              <div className="card-head">
                <h2>ADC clusters</h2>
                <p>clusters with a large ADC share</p>
              </div>
              <div className="card-body">
                {(a.clusters ?? []).length === 0 ? (
                  <p className="muted">No ADC-dominated clusters.</p>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                    {(a.clusters ?? []).map((c) => (
                      <Link key={c.cluster_id} href={`/?cluster=${c.cluster_id}`} style={{ color: "inherit", textDecoration: "none" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <span className="score-dot" style={{ background: clusterColor(c.cluster_id) }} />
                          <b style={{ fontWeight: 580 }}>{c.label}</b>
                        </div>
                        <div className="small muted" style={{ marginLeft: 17 }}>
                          {fmtInt(c.n_adc)} ADC of {fmtInt(c.size)} families ({fmtPct(c.share_adc)}) · growth {fmtSignedPct(c.growth_rate)}
                          {c.emergence_rank ? ` · emergence #${c.emergence_rank}` : ""}
                        </div>
                      </Link>
                    ))}
                  </div>
                )}
                {a.targets && a.targets.length > 0 && (
                  <div style={{ marginTop: 20 }}>
                    <div className="eyebrow">Most-targeted antigens</div>
                    <BarList rows={a.targets.slice(0, 8).map((t) => ({ label: t.label, value: t.n, title: t.symbol }))} />
                  </div>
                )}
              </div>
            </section>
          </div>

          <section className="section">
            <div className="card-head" style={{ padding: "0 0 10px" }}>
              <h2>ADC landscape</h2>
              <p>map filtered to ADC families · click a point to open it</p>
            </div>
            <MapExplorer preset={{ modality: ["adc"] }} embedded init={{ colorBy: "score" }} />
          </section>
        </>
      )}
    </div>
  );
}

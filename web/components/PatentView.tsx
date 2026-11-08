"use client";

import Link from "next/link";
import { getFamily } from "@/lib/data";
import { useAsync } from "@/lib/useAsync";
import type { FamilyBrief, FamilyDetail, LinkRow } from "@/lib/types";
import { modalityColor, seqColor, rgbaCss } from "@/lib/colors";
import { fmtDate, fmtInt, fmtNum, fmtPct, humanize, modalityShort } from "@/lib/format";
import { ShapWaterfall } from "./charts";
import { useMeta } from "./MetaContext";
import { ErrorState, Loading } from "./States";

const COMPONENT_LABELS: Record<string, string> = {
  assignee: "Assignee",
  target: "Target",
  modality: "Modality",
  drug_code: "Drug code",
  time: "Timing",
};

export default function PatentView({ id }: { id: string }) {
  const fam = useAsync(() => getFamily(id), [id]);
  return (
    <div className="page">
      {fam.error ? <ErrorState error={fam.error} /> : !fam.data ? <Loading height={520} /> : <Patent f={fam.data} />}
    </div>
  );
}

function TierBadge({ label }: { label: FamilyDetail["label"] }) {
  if (!label) return null;
  if (label.status === "excluded" || label.tier === null)
    return (
      <span className="badge excl" title={`Label window ends ${fmtDate(label.window_end)}; not yet elapsed`}>
        Unlabelled · window open until {label.window_end?.slice(0, 4)}
      </span>
    );
  const cls = `badge t${label.tier}`;
  const text = { 2: "Tier 2 · trial within window", 1: "Tier 1 · SEC / press only", 0: "Tier 0 · no signal in window" }[label.tier];
  return (
    <span className={cls} title={`Ground-truth label for a ${label.window_years}-year window ending ${fmtDate(label.window_end)}`}>
      {text}
    </span>
  );
}

function Patent({ f }: { f: FamilyDetail }) {
  const { meta } = useMeta();
  const isReal = (meta?.dataset ?? f.dataset) === "real";
  const ext = f.extraction;
  const s = f.score;
  const trials = f.links.filter((l) => l.source === "ctgov");
  const filings = f.links.filter((l) => l.source === "sec");

  return (
    <>
      <nav className="crumbs" aria-label="Breadcrumb">
        <Link href="/">Landscape</Link>
        {f.cluster && f.cluster.cluster_id >= 0 && (
          <>
            <span>/</span>
            <Link href={`/?cluster=${f.cluster.cluster_id}`}>{f.cluster.label}</Link>
          </>
        )}
        <span>/</span>
        <span className="mono">{f.family_id}</span>
      </nav>

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
        {ext?.modality && (
          <span className="chip">
            <span className="sw" style={{ background: modalityColor(ext.modality) }} />
            {ext.modality_label}
          </span>
        )}
        <TierBadge label={f.label} />
        {s?.split && <span className="badge" title="Temporal split used by the development model">{humanize(s.split)} split</span>}
      </div>
      <h1 className="patent-title">{f.title ?? `Family ${f.family_id}`}</h1>
      <div className="patent-meta">
        <span>
          <b>{f.assignee_primary ?? "Unknown assignee"}</b>
          {f.assignees.length > 1 && <span className="muted"> + {f.assignees.length - 1} co-assignee{f.assignees.length > 2 ? "s" : ""}</span>}
        </span>
        <span>Priority {fmtDate(f.priority_date)}</span>
        <span>
          Representative <span className="mono">{f.rep_publication_number ?? "–"}</span>
        </span>
        <span>{fmtInt(f.n_jurisdictions)} jurisdictions</span>
        {isReal && f.urls.google_patents && (
          <a href={f.urls.google_patents} target="_blank" rel="noreferrer">
            Google Patents ↗
          </a>
        )}
      </div>

      <div className="grid-main-side section">
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <section className="card">
            <div className="card-head">
              <h2>Extracted facts</h2>
              {ext?.extractor && (
                <p>
                  {ext.extractor.startsWith("llm") ? "LLM extraction" : "Rule-based extraction"} · prompt {ext.prompt_version}
                  {ext.valid === false && " · failed validation"}
                </p>
              )}
            </div>
            <div className="card-body">
              {ext ? (
                <dl className="facts">
                  <dt>Targets</dt>
                  <dd className="chips">
                    {ext.targets.length
                      ? ext.targets.map((t) => (
                          <Link key={t.symbol} className="chip" href={`/?q=${encodeURIComponent(t.symbol)}`} title="Find on the map">
                            {t.label}
                            {t.label !== t.symbol && <span className="chip-sym">{t.symbol}</span>}
                          </Link>
                        ))
                      : "–"}
                  </dd>
                  <dt>Modality</dt>
                  <dd>{ext.modality_label ?? "–"}</dd>
                  {ext.modality === "adc" && (
                    <>
                      <dt>Payload</dt>
                      <dd>{ext.payload ?? <span className="muted">not disclosed</span>}</dd>
                      <dt>Linker</dt>
                      <dd>{ext.linker ?? <span className="muted">not disclosed</span>}</dd>
                    </>
                  )}
                  <dt>Indications</dt>
                  <dd className="chips">{ext.indications.length ? ext.indications.map((i) => <span key={i} className="chip">{i}</span>) : "–"}</dd>
                  <dt>Claim type</dt>
                  <dd>{humanize(ext.claim_type)}</dd>
                  <dt>Drug codes</dt>
                  <dd className="chips">
                    {ext.drug_codes.length
                      ? ext.drug_codes.map((d) => (
                          <Link key={d} className="chip mono" href={`/?q=${encodeURIComponent(d)}`}>
                            {d}
                          </Link>
                        ))
                      : <span className="muted">none mentioned</span>}
                  </dd>
                  <dt>Claims</dt>
                  <dd>
                    {fmtInt(f.n_claims)} claims, {fmtInt(f.n_independent_claims)} independent
                  </dd>
                  <dt>CPC</dt>
                  <dd className="mono">{f.cpc_codes.slice(0, 6).join("  ")}</dd>
                  <dt>Citations</dt>
                  <dd>
                    {fmtInt(f.n_backward_citations)} backward
                    {f.n_forward_citations_in_subset !== null && <> · {fmtInt(f.n_forward_citations_in_subset)} forward from oncology families</>}
                  </dd>
                </dl>
              ) : (
                <p className="muted">No extraction available for this family.</p>
              )}
              {f.abstract && (
                <div style={{ marginTop: 16 }}>
                  <div className="eyebrow">Abstract</div>
                  <p className="ink2" style={{ lineHeight: 1.6 }}>
                    {f.abstract}
                  </p>
                </div>
              )}
              {f.independent_claims.length > 0 && (
                <details className="claims" style={{ marginTop: 14 }}>
                  <summary>Independent claims ({f.independent_claims.length})</summary>
                  <ol>
                    {f.independent_claims.map((c, i) => (
                      <li key={i}>{c}</li>
                    ))}
                  </ol>
                </details>
              )}
            </div>
          </section>

        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <section className="card">
            <div className="card-head">
              <h2>Development score</h2>
              <p>{meta ? `${meta.window_years}-year window` : ""}</p>
            </div>
            <div className="card-body">
              {s ? (
                <>
                  <div className="score-hero">
                    <div className="big num">{fmtPct(s.score)}</div>
                    <div className="cap">
                      Estimated probability of a trial or SEC-disclosed program within {meta?.window_years ?? "N"} years of priority.
                      {s.percentile !== null && (s.percentile >= 0.99
                        ? <> In the top 1% of families.</>
                        : <> Higher than {fmtPct(Math.floor(s.percentile * 100) / 100)} of families.</>)}
                    </div>
                  </div>
                  <div className="meter" aria-hidden="true">
                    <div style={{ width: `${Math.max(1, s.score * 100)}%` }} />
                  </div>
                  {s.score_tier2 !== null && (
                    <p className="small muted" style={{ marginTop: 8 }}>
                      P(trial within window, multiclass model): <b className="ink2">{fmtPct(s.score_tier2)}</b>
                    </p>
                  )}
                  {f.label && f.label.status === "labeled" && (
                    <p className="small" style={{ marginTop: 8 }}>
                      Observed outcome: <TierBadge label={f.label} />
                      {f.label.first_trial_date && <span className="muted"> · first linked trial {fmtDate(f.label.first_trial_date)}</span>}
                    </p>
                  )}
                </>
              ) : (
                <p className="muted">This family has no development score.</p>
              )}
            </div>
          </section>

          {f.forecast && (
            <section className="card card-pad">
              <div className="eyebrow">Citation forecast (GNN)</div>
              <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
                <span style={{ fontSize: 24, fontWeight: 650 }} className="num">
                  {fmtNum(f.forecast.predicted_future_citations, 1)}
                </span>
                <span className="small ink2">
                  expected new citations, next 3 years
                  {f.forecast.percentile !== null && <> · {ordinal(Math.min(99, Math.floor(f.forecast.percentile * 100)))} percentile</>}
                </span>
              </div>
              <p className="tiny muted" style={{ marginTop: 4 }}>
                Poisson model on GraphSAGE node embeddings, fitted on in-subset citations up to {f.forecast.split_year}.
              </p>
            </section>
          )}
        </div>
      </div>

      {s && s.contributions.length > 0 && s.base_value !== null && (
        <section className="card section">
          <div className="card-head">
            <h2>Why this score</h2>
            <p>SHAP contributions of the top features, in log-odds; the axis is labelled in probability</p>
          </div>
          <div className="card-body">
            <ShapWaterfall base={s.base_value} contributions={s.contributions} other={s.other} final={s.logit} />
            {s.base_value_method === "derived" && (
              <p className="tiny muted" style={{ marginTop: 6 }}>
                Base value derived as logit(score) − ΣSHAP.
              </p>
            )}
          </div>
        </section>
      )}


      <section className="card section">
        <div className="card-head">
          <h2>Development signals</h2>
          <p>
            {trials.length} trial{trials.length === 1 ? "" : "s"} · {filings.length} SEC filing{filings.length === 1 ? "" : "s"} linked
            {meta?.min_confidence !== undefined && meta?.min_confidence !== null && <> · threshold {fmtPct(meta.min_confidence)}</>}
          </p>
        </div>
        <div className="card-body">
          {f.links.length === 0 ? (
            <p className="muted">
              No trial or SEC filing was linked to this family above the confidence threshold.
              {f.below_threshold && f.below_threshold.n > 0 && ` ${f.below_threshold.n} lower-confidence candidates were considered.`}
            </p>
          ) : (
            f.links.map((l) => <LinkCard key={`${l.source}:${l.record_id}`} l={l} isReal={isReal} weights={meta?.link_weights} />)
          )}
          {f.below_threshold && f.below_threshold.n > 0 && f.links.length > 0 && (
            <details className="claims" style={{ marginTop: 12 }}>
              <summary>
                {f.below_threshold.n} candidate{f.below_threshold.n > 1 ? "s" : ""} below threshold (audit trail)
              </summary>
              <div style={{ marginTop: 10 }}>
                {f.below_threshold.top.map((l) => (
                  <LinkCard key={`b:${l.source}:${l.record_id}`} l={l} isReal={isReal} weights={meta?.link_weights} muted />
                ))}
              </div>
            </details>
          )}
        </div>
      </section>

      <section className="card section">
        <div className="card-head">
          <h2>Nearest neighbours</h2>
          <p>Most similar families by embedding cosine similarity</p>
        </div>
        <div className="card-body">
          {f.neighbors.length ? <NeighborTable rows={f.neighbors} /> : <p className="muted">No neighbours available.</p>}
        </div>
      </section>
    </>
  );
}

function LinkCard({ l, isReal, weights, muted }: { l: LinkRow; isReal: boolean; weights?: Record<string, number>; muted?: boolean }) {
  const r = l.record;
  const isTrial = l.source === "ctgov";
  const url = r.url;
  const conf = l.confidence ?? 0;
  return (
    <div className="link-card" style={muted ? { background: "var(--surface-2)" } : undefined}>
      <div className="lc-head">
        <div>
          <div className="lc-title">
            <span className={`src-tag ${isTrial ? "ctgov" : "sec"}`}>{isTrial ? "TRIAL" : "SEC"}</span>
            {r.title ?? l.record_id}
          </div>
          <div className="lc-meta">
            {isReal && url ? (
              <a href={url} target="_blank" rel="noreferrer" className="mono">
                {l.record_id} ↗
              </a>
            ) : (
              <span className="mono">{l.record_id}</span>
            )}
            {" · "}
            {l.sponsor}
            {" · "}
            {fmtDate(l.record_date)}
            {l.lag_years !== null && <> · {fmtNum(l.lag_years, 1)} yrs after priority</>}
            {isTrial && l.phase && <> · {l.phase.replace(/PHASE/g, "Phase ").replace(/\//g, "/")}</>}
            {isTrial && l.is_interventional === false && <> · observational</>}
          </div>
        </div>
        <div className="conf">
          <div className="v" style={{ color: conf >= 0.8 ? "var(--ink)" : "var(--ink-2)" }}>
            {fmtPct(conf)}
          </div>
          <div className="l">link confidence</div>
        </div>
      </div>
      <div className="components" aria-label="Confidence components">
        {Object.entries(l.components).map(([k, v]) => (
          <div className="comp" key={k} title={weights?.[k] ? `score ${fmtNum(v, 2)} × weight ${weights[k]} = ${fmtNum((v ?? 0) * weights[k], 2)}` : undefined}>
            <div className="cl">
              <span>{COMPONENT_LABELS[k] ?? k}</span>
              <span className="num">{fmtNum(v, 2)}</span>
            </div>
            <div className="bar">
              <div style={{ width: `${Math.max(0, Math.min(1, v ?? 0)) * 100}%`, opacity: v ? 1 : 0 }} />
            </div>
            {weights?.[k] !== undefined && (
              <div className="tiny muted num" style={{ marginTop: 2 }}>
                w {weights[k]} → {fmtNum(l.contributions[k], 2)}
              </div>
            )}
          </div>
        ))}
      </div>
      {!isTrial && r.snippet && <div className="snippet">{r.snippet}</div>}
      {isTrial && r.conditions && r.conditions.length > 0 && (
        <div className="small muted" style={{ marginTop: 8 }}>
          Conditions: {r.conditions.join(", ")} {r.interventions?.length ? <>· Interventions: {r.interventions.join(", ")}</> : null}
        </div>
      )}
    </div>
  );
}

export function ScoreCell({ score }: { score: number | null }) {
  if (score === null) return <span className="muted">–</span>;
  return (
    <span className="score-cell num">
      <span className="score-dot" style={{ background: rgbaCss(seqColor(score / 0.8)) }} />
      {fmtPct(score)}
    </span>
  );
}

function NeighborTable({ rows }: { rows: FamilyBrief[] }) {
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th className="num">#</th>
            <th>Similarity</th>
            <th>Family</th>
            <th>Assignee</th>
            <th className="num">Year</th>
            <th>Modality</th>
            <th className="num">Score</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.family_id}>
              <td className="num muted">{r.rank}</td>
              <td className="num nowrap">
                <span className="sim-bar">
                  <span style={{ width: `${Math.max(0, (r.similarity ?? 0)) * 100}%` }} />
                </span>
                {fmtNum(r.similarity, 2)}
              </td>
              <td className="title-cell">
                <Link href={`/patent/${encodeURIComponent(r.family_id)}`}>{r.title}</Link>
              </td>
              <td className="nowrap">{r.assignee}</td>
              <td className="num">{r.year}</td>
              <td className="nowrap">
                <span className="chip">
                  <span className="sw" style={{ background: modalityColor(r.modality) }} />
                  {modalityShort(r.modality)}
                </span>
              </td>
              <td className="num">
                <ScoreCell score={r.score} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ordinal(n: number): string {
  const s = ["th", "st", "nd", "rd"], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

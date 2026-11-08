"use client";

import { useMeta } from "@/components/MetaContext";
import { API_URL, BUILD_DISCLAIMER, DATA_MODE } from "@/lib/data";
import { fmtInt } from "@/lib/format";

export default function AboutPage() {
  const { meta } = useMeta();
  const w = meta?.window_years ?? 5;
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Methods</div>
          <h1>About OncoPatent Signal</h1>
          <p>Which oncology patents turn into real drug programs, and where is the field heading?</p>
        </div>
      </div>

      <div className="grid-main-side">
        <div className="prose">
          <p>
            OncoPatent Signal is an independent research system built on public data. It ingests oncology patent families,
            extracts structured facts from each one, links them to real-world development signals, predicts which families
            become programs, and maps where the field is moving. The unit of analysis is the <strong>patent family</strong>,
            so one invention filed in many jurisdictions counts once.
          </p>

          <h2>Pipeline</h2>
          <ol>
            <li>
              <strong>Ingestion.</strong> Google Patents Public Datasets on BigQuery, filtered to oncology by CPC (A61P35,
              C07K16/30, A61K47/68) plus a title/abstract keyword pass, deduplicated to families.
            </li>
            <li>
              <strong>Extraction.</strong> From the abstract and independent claims: targets (HGNC symbols), modality, ADC
              payload and linker, indications, claim type and drug codes, validated against a schema.
            </li>
            <li>
              <strong>Linking.</strong> Candidate ClinicalTrials.gov studies and SEC filings are scored on assignee, target,
              modality, drug-code and timing agreement, combined into a link confidence. Every component is shown on the patent
              page.
            </li>
            <li>
              <strong>Labels.</strong> Tier 2: a linked interventional trial within {w} years of priority. Tier 1: an SEC or
              press signal only. Tier 0: no signal and the window has elapsed. Families whose window has not elapsed are
              excluded from training.
            </li>
            <li>
              <strong>Development model.</strong> Gradient-boosted trees on features available shortly after the priority date
              (claim breadth, claim type, modality, target novelty, assignee track record, family size, early citations,
              embedding novelty), with a strict temporal split and a leakage audit. SHAP values explain each score.
            </li>
            <li>
              <strong>Embeddings and graph.</strong> A citation-fine-tuned text encoder places families on the map (UMAP) and
              finds neighbours; HDBSCAN forms clusters; a GraphSAGE model on the citation graph forecasts which areas will draw
              citations next.
            </li>
            <li>
              <strong>Landscape.</strong> Emergence ranks clusters by recent filing growth relative to size; white space compares
              patent growth against publication growth per target.
            </li>
          </ol>

          <h2>Reading the scores</h2>
          <p>
            A development score is a statistical estimate of how likely a family is to be followed by a linked clinical or
            SEC-disclosed program within the label window. It is learned from historical outcomes, so it reflects past patterns
            of who develops what. It says nothing about validity, scope or enforceability of any patent.
          </p>
          <p>
            Links between patents and programs are inferred, not declared. A high-confidence link means the sponsor, target,
            modality and timing agree; it does not establish that the patent covers the program.
          </p>

          <div className="disclaimer-box">
            <b>Disclaimer.</b> {meta?.disclaimer || BUILD_DISCLAIMER}
          </div>
        </div>

        <aside className="card card-pad" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div>
            <div className="eyebrow">This build</div>
            {meta ? (
              <dl className="facts" style={{ gridTemplateColumns: "120px 1fr" }}>
                <dt>Dataset</dt>
                <dd>
                  <b>{meta.dataset}</b>
                  {meta.dataset !== "real" && <span className="muted"> (synthetic)</span>}
                </dd>
                <dt>Data as of</dt>
                <dd>{meta.as_of}</dd>
                <dt>Label window</dt>
                <dd>{meta.window_years} years</dd>
                <dt>Families</dt>
                <dd className="num">{fmtInt(meta.counts.families)}</dd>
                <dt>Clusters</dt>
                <dd className="num">{fmtInt(meta.counts.clusters)}</dd>
                <dt>Linked families</dt>
                <dd className="num">{fmtInt(meta.counts.linked_families)}</dd>
                <dt>Trials · filings</dt>
                <dd className="num">
                  {fmtInt(meta.counts.trials)} · {fmtInt(meta.counts.sec_filings)}
                </dd>
                <dt>Labelled</dt>
                <dd className="num">
                  {fmtInt(meta.counts.labeled)} ({fmtInt(meta.counts.excluded)} too recent)
                </dd>
                <dt>Exported</dt>
                <dd>{meta.generated_at.replace("T", " ")}</dd>
              </dl>
            ) : (
              <p className="muted">Loading…</p>
            )}
          </div>
          <div>
            <div className="eyebrow">Data mode</div>
            <p className="small ink2">
              {DATA_MODE === "api" ? (
                <>
                  Live backend at <span className="mono">{API_URL}</span>
                </>
              ) : (
                <>Static export (JSON files served with the site, no backend)</>
              )}
            </p>
          </div>
          {meta && meta.tables_missing.length > 0 && (
            <div>
              <div className="eyebrow">Not available in this build</div>
              <p className="small ink2">{meta.tables_missing.join(", ")}</p>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

// JSON shapes shared by the API (`/api/*`) and the static export (`/data/*.json`).
// Produced by src/oncopatent/export/store.py - keep in sync.

export type DataMode = "api" | "static";

export interface Meta {
  project: string;
  dataset: string;
  is_synthetic: boolean;
  as_of: string;
  window_years: number;
  disclaimer: string;
  generated_at: string;
  mode?: DataMode;
  counts: {
    families: number;
    mapped: number;
    clusters: number;
    extractions: number;
    trials: number;
    sec_filings: number;
    links: number;
    linked_families: number;
    labeled: number;
    excluded: number;
    tiers: Record<string, number>;
    scored: number;
    adc: number;
    citations: number;
  };
  views: Record<"map" | "scores" | "shap" | "emerging" | "whitespace" | "adc" | "gnn" | "links", boolean>;
  tables_present: string[];
  tables_missing: string[];
  year_range: [number, number] | null;
  modalities: { key: string; label: string }[];
  link_weights: Record<string, number>;
  min_confidence: number | null;
  emergence_recent_years: number | null;
  whitespace_recent_years: number | null;
  gnn_split_year: number | null;
  devmodel_test_from_year: number | null;
  feature_horizon_months: number | null;
}

/** Columnar point set. Index i across all arrays is one family. */
export interface Points {
  n: number;
  n_total: number;
  id: string[];
  x: number[];
  y: number[];
  cluster: number[];
  modality: number[];
  score: (number | null)[];
  year: (number | null)[];
  target: number[];
  assignee: number[];
  tier: (number | null)[];
  dict: {
    modality: string[];
    modality_label: string[];
    target: string[];
    target_label: string[];
    assignee: string[];
  };
  bounds: { x: [number, number]; y: [number, number] };
  years: [number, number];
}

export interface PointFilters {
  yearMin?: number;
  yearMax?: number;
  modality?: string[];
  cluster?: number[];
  minScore?: number;
}

export interface TargetRef {
  symbol: string;
  label: string;
}

export interface FamilyBrief {
  family_id: string;
  title: string | null;
  assignee: string | null;
  year: number | null;
  modality: string | null;
  top_target: string | null;
  targets: string[];
  payload: string | null;
  linker: string | null;
  drug_codes: string[];
  score: number | null;
  tier: number | null;
  cluster_id: number | null;
  match?: string[];
  rank?: number | null;
  similarity?: number | null;
  forecast?: number | null;
  forecast_pct?: number | null;
}

export interface Cluster {
  cluster_id: number;
  label: string;
  size: number;
  centroid: [number, number] | null;
  top_targets: TargetRef[];
  top_modalities: { key: string; label: string }[];
  top_assignees: string[];
  representative: FamilyBrief[];
  yearly_counts: [number, number][];
  growth_rate: number | null;
  emergence_score: number | null;
  emergence_rank: number | null;
  forecast_citation_score: number | null;
  mean_score: number | null;
  n_adc: number;
  share_adc: number;
  /** therapeutic | mixed (delivery platforms, diagnostics) | non_therapeutic (devices, imaging, food) */
  scope?: "therapeutic" | "mixed" | "non_therapeutic" | null;
  therapeutic_share?: number | null;
  emergence_rank_therapeutic?: number | null;
  /** core members plus noise points soft-assigned to this cluster on the map */
  size_with_soft?: number | null;
}

export interface Emerging {
  available: boolean;
  recent_years: number | null;
  years: [number, number] | null;
  gnn_available: boolean;
  gnn_split_year: number | null;
  clusters: Cluster[];
  top_forecast_families: FamilyBrief[];
}

export interface WhitespaceRow {
  topic: string;
  topic_label: string;
  modality: string | null;
  modality_label: string | null;
  n_patents_recent: number | null;
  n_patents_prev: number | null;
  n_pubs_recent: number | null;
  n_pubs_prev: number | null;
  patent_growth: number | null;
  pub_growth: number | null;
  whitespace_score: number | null;
  source: string | null;
}

export interface Whitespace {
  available: boolean;
  source: string | string[] | null;
  recent_years?: number | null;
  rows: WhitespaceRow[];
}

export interface Breakdown {
  name: string;
  n: number;
  mean_score: number | null;
  first_year: number | null;
}

export interface Matrix {
  rows: string[];
  cols: string[];
  col_labels?: string[];
  values: number[][];
}

export interface Adc {
  available: boolean;
  n_adc: number;
  n_total: number;
  share?: number;
  mean_score?: number | null;
  mean_score_all?: number | null;
  n_with_trial?: number;
  payloads?: Breakdown[];
  linkers?: Breakdown[];
  targets?: (TargetRef & { n: number })[];
  payload_target?: Matrix;
  linker_payload?: Matrix;
  by_year?: { year: number; n: number; by_payload: Record<string, number> }[];
  payload_order?: string[];
  top_families?: FamilyBrief[];
  clusters?: Pick<Cluster, "cluster_id" | "label" | "size" | "n_adc" | "share_adc" | "mean_score" | "emergence_rank" | "growth_rate" | "top_targets" | "centroid">[];
}

export interface SearchResult {
  query: string;
  target: string | null;
  target_label?: string | null;
  total: number;
  results: FamilyBrief[];
  ids: string[];
}

export interface SearchIndex {
  aliases: Record<string, string>;
  target_labels: Record<string, string>;
  id: string[];
  title: string[];
  assignees: string[];
  targets: string[];
  drug_codes: string[];
  payload: string[];
  linker: string[];
}

export interface LinkRow {
  source: "ctgov" | "sec" | string;
  record_id: string;
  record_date: string | null;
  sponsor: string | null;
  confidence: number | null;
  lag_years: number | null;
  is_interventional: boolean | null;
  phase: string | null;
  components: Record<"assignee" | "target" | "modality" | "drug_code" | "time", number | null>;
  contributions: Record<string, number | null>;
  above_threshold: boolean;
  record: {
    title?: string | null;
    sponsor?: string | null;
    phases?: string[];
    study_type?: string | null;
    conditions?: string[];
    interventions?: string[];
    start_date?: string | null;
    url?: string | null;
    company_name?: string | null;
    form?: string | null;
    filed_date?: string | null;
    snippet?: string | null;
    drug_codes?: string[];
  };
}

export interface ShapContribution {
  feature: string;
  label: string;
  value: number | null;
  shap: number;
}

export interface FamilyDetail {
  family_id: string;
  dataset: string;
  title: string | null;
  abstract: string | null;
  independent_claims: string[];
  n_claims: number | null;
  n_independent_claims: number | null;
  priority_date: string | null;
  earliest_filing_date: string | null;
  earliest_publication_date: string | null;
  priority_year: number | null;
  assignees: string[];
  assignee_primary: string | null;
  inventors: string[];
  cpc_codes: string[];
  cpc_main: string | null;
  countries: string[];
  n_jurisdictions: number | null;
  publication_numbers: string[];
  rep_publication_number: string | null;
  n_backward_citations: number | null;
  n_forward_citations_in_subset: number | null;
  n_backward_citations_in_subset: number | null;
  extraction: {
    targets: TargetRef[];
    modality: string | null;
    modality_label: string | null;
    payload: string | null;
    linker: string | null;
    indications: string[];
    claim_type: string | null;
    drug_codes: string[];
    extractor: string | null;
    prompt_version: string | null;
    valid: boolean | null;
  } | null;
  cluster: { cluster_id: number; label: string } | null;
  point: { x: number; y: number } | null;
  label: {
    status: string | null;
    tier: number | null;
    tier_label: string | null;
    window_years: number | null;
    window_end: string | null;
    first_trial_date: string | null;
    first_sec_date: string | null;
    max_link_confidence: number | null;
    n_linked_trials: number | null;
    n_linked_filings: number | null;
  } | null;
  score: {
    score: number;
    score_tier2: number | null;
    split: string | null;
    percentile: number | null;
    base_value: number | null;
    base_value_method: "stored" | "derived" | null;
    logit: number;
    space: string;
    contributions: ShapContribution[];
    other: { n: number; shap: number } | null;
  } | null;
  links: LinkRow[];
  below_threshold: { n: number; top: LinkRow[] } | null;
  neighbors: FamilyBrief[];
  forecast: { predicted_future_citations: number | null; percentile: number | null; split_year: number | null } | null;
  urls: { google_patents?: string };
}

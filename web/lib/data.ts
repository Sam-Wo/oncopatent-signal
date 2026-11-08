// The one data-access module. Every page goes through these functions, which hide whether the
// data comes from the FastAPI backend (NEXT_PUBLIC_DATA_MODE=api) or from the static JSON export
// (NEXT_PUBLIC_DATA_MODE=static). Both deliver identical JSON shapes (see lib/types.ts).

import type {
  Adc,
  Cluster,
  DataMode,
  Emerging,
  FamilyBrief,
  FamilyDetail,
  Meta,
  PointFilters,
  Points,
  SearchIndex,
  SearchResult,
  Whitespace,
} from "./types";

export const DATA_MODE: DataMode = process.env.NEXT_PUBLIC_DATA_MODE === "static" ? "static" : "api";
export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
export const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH || "";
export const STATIC_DATA_URL = (process.env.NEXT_PUBLIC_STATIC_DATA_URL || `${BASE_PATH}/data`).replace(/\/$/, "");
export const BUILD_DISCLAIMER = process.env.NEXT_PUBLIC_DISCLAIMER || "";

export class DataError extends Error {
  constructor(
    message: string,
    public status?: number,
  ) {
    super(message);
  }
}

const cache = new Map<string, Promise<unknown>>();

async function fetchJson<T>(url: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { headers: { accept: "application/json" } });
  } catch {
    throw new DataError(
      DATA_MODE === "api"
        ? `Cannot reach the API at ${API_URL}. Start it with: python -m uvicorn oncopatent.api.app:app`
        : `Cannot load ${url}.`,
    );
  }
  if (!res.ok) {
    let detail = "";
    try {
      detail = (await res.json())?.detail ?? "";
    } catch {
      /* not JSON */
    }
    throw new DataError(detail || `${res.status} ${res.statusText} for ${url}`, res.status);
  }
  return (await res.json()) as T;
}

function cached<T>(key: string, load: () => Promise<T>): Promise<T> {
  const hit = cache.get(key);
  if (hit) return hit as Promise<T>;
  const p = load().catch((e) => {
    cache.delete(key); // allow retry
    throw e;
  });
  cache.set(key, p);
  return p;
}

const apiUrl = (path: string, params?: Record<string, string | number | undefined>) => {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) if (v !== undefined && v !== "") q.set(k, String(v));
  const qs = q.toString();
  return `${API_URL}/api/${path}${qs ? `?${qs}` : ""}`;
};
const staticUrl = (file: string) => `${STATIC_DATA_URL}/${file}`;

// ------------------------------------------------------------------------------------------------
// Public API
// ------------------------------------------------------------------------------------------------

export function getMeta(): Promise<Meta> {
  return cached("meta", () => fetchJson<Meta>(DATA_MODE === "api" ? apiUrl("meta") : staticUrl("meta.json")));
}

function getAllPoints(): Promise<Points> {
  return cached("points", () => fetchJson<Points>(DATA_MODE === "api" ? apiUrl("points") : staticUrl("points.json")));
}

/** Points, optionally pre-filtered. API mode filters server-side; static mode filters the full set locally. */
export async function getPoints(f: PointFilters = {}): Promise<Points> {
  const empty = !f.yearMin && !f.yearMax && !f.modality?.length && !f.cluster?.length && f.minScore === undefined;
  if (empty) return getAllPoints();
  if (DATA_MODE === "api") {
    const key = `points:${JSON.stringify(f)}`;
    return cached(key, () =>
      fetchJson<Points>(
        apiUrl("points", {
          year_min: f.yearMin,
          year_max: f.yearMax,
          modality: f.modality?.join(","),
          cluster: f.cluster?.join(","),
          min_score: f.minScore,
        }),
      ),
    );
  }
  return filterPoints(await getAllPoints(), f);
}

export function getClusters(): Promise<Cluster[]> {
  return cached("clusters", () => fetchJson<Cluster[]>(DATA_MODE === "api" ? apiUrl("clusters") : staticUrl("clusters.json")));
}

export function getEmerging(): Promise<Emerging> {
  return cached("emerging", () => fetchJson<Emerging>(DATA_MODE === "api" ? apiUrl("emerging") : staticUrl("emerging.json")));
}

export function getWhitespace(): Promise<Whitespace> {
  return cached("whitespace", () =>
    fetchJson<Whitespace>(DATA_MODE === "api" ? apiUrl("whitespace") : staticUrl("whitespace.json")),
  );
}

export function getAdc(): Promise<Adc> {
  return cached("adc", () => fetchJson<Adc>(DATA_MODE === "api" ? apiUrl("adc") : staticUrl("adc.json")));
}

export function getFamily(id: string): Promise<FamilyDetail> {
  const safe = id.replace(/[^A-Za-z0-9._-]/g, "_");
  return cached(`family:${id}`, () =>
    fetchJson<FamilyDetail>(
      DATA_MODE === "api" ? apiUrl(`families/${encodeURIComponent(id)}`) : staticUrl(`families/${safe}.json`),
    ),
  );
}

export async function searchFamilies(q: string, limit = 50): Promise<SearchResult> {
  const query = q.trim();
  if (!query) return { query, target: null, total: 0, results: [], ids: [] };
  if (DATA_MODE === "api") {
    return cached(`search:${query.toLowerCase()}:${limit}`, () => fetchJson<SearchResult>(apiUrl("search", { q: query, limit })));
  }
  const [idx, pts] = await Promise.all([
    cached("search-index", () => fetchJson<SearchIndex>(staticUrl("search.json"))),
    getAllPoints(),
  ]);
  return searchStatic(idx, pts, query, limit);
}

// ------------------------------------------------------------------------------------------------
// Static-mode implementations (mirror src/oncopatent/export/store.py)
// ------------------------------------------------------------------------------------------------

export function filterPoints(p: Points, f: PointFilters): Points {
  const mods = f.modality?.length ? new Set(f.modality.map((m) => p.dict.modality.indexOf(m))) : null;
  const cls = f.cluster?.length ? new Set(f.cluster) : null;
  const keep: number[] = [];
  for (let i = 0; i < p.n; i++) {
    const y = p.year[i];
    if (f.yearMin !== undefined && (y === null || y < f.yearMin)) continue;
    if (f.yearMax !== undefined && (y === null || y > f.yearMax)) continue;
    if (mods && !mods.has(p.modality[i])) continue;
    if (cls && !cls.has(p.cluster[i])) continue;
    if (f.minScore !== undefined && (p.score[i] ?? -1) < f.minScore) continue;
    keep.push(i);
  }
  const pick = <T,>(a: T[]) => keep.map((i) => a[i]);
  return {
    ...p,
    n: keep.length,
    id: pick(p.id),
    x: pick(p.x),
    y: pick(p.y),
    cluster: pick(p.cluster),
    modality: pick(p.modality),
    score: pick(p.score),
    year: pick(p.year),
    target: pick(p.target),
    assignee: pick(p.assignee),
    tier: pick(p.tier),
  };
}

const PREFIXES = ["anti-", "anti "];
const SUFFIXES = ["-directed", "-targeted", "-targeting", "-positive", "-expressing", " protein", " gene"];

export function normalizeTarget(q: string, aliases: Record<string, string>): string | null {
  const key = q.trim().toLowerCase();
  if (!key) return null;
  if (aliases[key]) return aliases[key];
  for (const p of PREFIXES) if (key.startsWith(p) && aliases[key.slice(p.length)]) return aliases[key.slice(p.length)];
  for (const s of SUFFIXES) if (key.endsWith(s) && aliases[key.slice(0, -s.length)]) return aliases[key.slice(0, -s.length)];
  return null;
}

function searchStatic(idx: SearchIndex, pts: Points, q: string, limit: number): SearchResult {
  const ql = q.toLowerCase();
  const sym = normalizeTarget(q, idx.aliases);
  const pos = new Map(pts.id.map((id, i) => [id, i]));
  const hits: { i: number; s: number; sc: number; why: string[] }[] = [];
  for (let i = 0; i < idx.id.length; i++) {
    let s = 0;
    const why: string[] = [];
    const targets = idx.targets[i] ? idx.targets[i].split(" ") : [];
    if (sym && targets.includes(sym)) (s += 4), why.push("target");
    if (idx.drug_codes[i] && idx.drug_codes[i].split(" ").some((d) => d.toLowerCase().includes(ql))) (s += 3), why.push("drug code");
    if (idx.assignees[i].includes(ql)) (s += 2), why.push("assignee");
    if (ql.length >= 3) {
      if (idx.title[i].toLowerCase().includes(ql)) (s += 1), why.push("title");
      if (idx.payload[i].toLowerCase() === ql || idx.linker[i].toLowerCase() === ql) (s += 1.5), why.push("payload/linker");
    }
    if (s > 0) {
      const pi = pos.get(idx.id[i]);
      hits.push({ i, s, sc: pi !== undefined ? (pts.score[pi] ?? -1) : -1, why });
    }
  }
  hits.sort((a, b) => b.s - a.s || b.sc - a.sc);
  const results: FamilyBrief[] = hits.slice(0, limit).map(({ i, why }) => {
    const pi = pos.get(idx.id[i]);
    const targets = idx.targets[i] ? idx.targets[i].split(" ") : [];
    return {
      family_id: idx.id[i],
      title: idx.title[i] || null,
      assignee: pi !== undefined ? pts.dict.assignee[pts.assignee[pi]] ?? null : null,
      year: pi !== undefined ? pts.year[pi] : null,
      modality: pi !== undefined ? pts.dict.modality[pts.modality[pi]] ?? null : null,
      top_target: targets[0] ?? null,
      targets,
      payload: idx.payload[i] || null,
      linker: idx.linker[i] || null,
      drug_codes: idx.drug_codes[i] ? idx.drug_codes[i].split(" ") : [],
      score: pi !== undefined ? pts.score[pi] : null,
      tier: pi !== undefined ? pts.tier[pi] : null,
      cluster_id: pi !== undefined ? pts.cluster[pi] : null,
      match: why,
    };
  });
  return {
    query: q,
    target: sym,
    target_label: sym ? (idx.target_labels?.[sym] ?? sym) : null,
    total: hits.length,
    results,
    ids: hits.slice(0, 5000).map((h) => idx.id[h.i]),
  };
}

"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";
import DeckMap, { type ColorBy } from "./DeckMap";
import { getClusters, getFamily, getPoints, searchFamilies } from "@/lib/data";
import { useAsync } from "@/lib/useAsync";
import type { Cluster, PointFilters, Points, SearchResult } from "@/lib/types";
import { clusterColor, modalityColor, rgbaCss, seqColor } from "@/lib/colors";
import { fmtInt, fmtPct, modalityShort, TIER_TEXT } from "@/lib/format";
import { ErrorState, Loading } from "./States";

export interface ExplorerInit {
  q?: string;
  cluster?: number | null;
  modality?: string[];
  colorBy?: ColorBy;
}

interface Props {
  /** server/API-side pre-filter (e.g. the ADC showcase) */
  preset?: PointFilters;
  init?: ExplorerInit;
  embedded?: boolean;
  title?: string;
  lede?: React.ReactNode;
  /** reflect search/filters into the URL (landscape page only) */
  syncUrl?: boolean;
}

function SearchIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="7" cy="7" r="4.8" stroke="currentColor" strokeWidth="1.6" />
      <path d="M10.6 10.6 14 14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

function YearRange({ min, max, value, onChange }: { min: number; max: number; value: [number, number]; onChange: (v: [number, number]) => void }) {
  const span = Math.max(1, max - min);
  const l = ((value[0] - min) / span) * 100;
  const r = ((value[1] - min) / span) * 100;
  return (
    <div className="range2">
      <div className="track" />
      <div className="fill" style={{ left: `${l}%`, width: `${r - l}%` }} />
      <input
        type="range"
        min={min}
        max={max}
        value={value[0]}
        aria-label="From priority year"
        onChange={(e) => onChange([Math.min(Number(e.target.value), value[1]), value[1]])}
      />
      <input
        type="range"
        min={min}
        max={max}
        value={value[1]}
        aria-label="To priority year"
        onChange={(e) => onChange([value[0], Math.max(Number(e.target.value), value[0])])}
      />
    </div>
  );
}

export default function MapExplorer({ preset, init, embedded, title, lede, syncUrl }: Props) {
  const router = useRouter();
  const pts = useAsync(() => getPoints(preset), [JSON.stringify(preset ?? {})]);
  const cls = useAsync(() => getClusters().catch(() => [] as Cluster[]), []);
  if (pts.error) return <ErrorState error={pts.error} />;
  if (!pts.data || !cls.data) return <Loading height={embedded ? 560 : 640} label="Loading map" />;
  if (pts.data.n === 0) return <div className="state muted">No families match this view.</div>;
  return (
    <Explorer
      points={pts.data}
      clusters={cls.data}
      init={init}
      embedded={embedded}
      title={title}
      lede={lede}
      syncUrl={syncUrl}
      onOpen={(id) => router.push(`/patent/${encodeURIComponent(id)}`)}
    />
  );
}

function Explorer({
  points,
  clusters,
  init,
  embedded,
  title,
  lede,
  syncUrl,
  onOpen,
}: {
  points: Points;
  clusters: Cluster[];
  init?: ExplorerInit;
  embedded?: boolean;
  title?: string;
  lede?: React.ReactNode;
  syncUrl?: boolean;
  onOpen: (id: string) => void;
}) {
  const [y0, y1] = points.years;
  const [colorBy, setColorBy] = useState<ColorBy>(init?.colorBy ?? "cluster");
  const [years, setYears] = useState<[number, number]>([y0, y1]);
  const presentMods = useMemo(() => {
    const s = new Set(points.modality);
    return points.dict.modality.map((m, i) => ({ key: m, i, n: 0 })).filter((m) => s.has(m.i));
  }, [points]);
  const [mods, setMods] = useState<Set<string>>(() => new Set(init?.modality?.length ? init.modality : presentMods.map((m) => m.key)));
  const [minScore, setMinScore] = useState(0);
  const [cluster, setCluster] = useState<number | null>(init?.cluster ?? null);
  const [query, setQuery] = useState(init?.q ?? "");
  const [search, setSearch] = useState<SearchResult | null>(null);
  const [searching, setSearching] = useState(false);
  // cluster labels crowd small screens: default off below 720px
  const [showLabels, setShowLabels] = useState(() => typeof window === "undefined" || window.innerWidth >= 720);
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const [titles, setTitles] = useState<Record<string, string>>({});
  const hoverTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mapBoxRef = useRef<HTMLDivElement>(null);

  const hasScore = useMemo(() => points.score.some((s) => s !== null), [points]);
  const scoreDomain = useMemo<[number, number]>(() => {
    const s = points.score.filter((v): v is number => v !== null).sort((a, b) => a - b);
    if (!s.length) return [0, 1];
    return [0, Math.max(0.05, s[Math.floor(s.length * 0.98)] ?? 1)];
  }, [points]);
  const clusterById = useMemo(() => new Map(clusters.map((c) => [c.cluster_id, c])), [clusters]);

  // debounced search
  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setSearch(null);
      return;
    }
    setSearching(true);
    const t = setTimeout(() => {
      searchFamilies(q, 25)
        .then(setSearch)
        .catch(() => setSearch(null))
        .finally(() => setSearching(false));
    }, 220);
    return () => clearTimeout(t);
  }, [query]);

  // reflect state into the URL without navigation
  useEffect(() => {
    if (!syncUrl) return;
    const u = new URL(window.location.href);
    const set = (k: string, v: string | null) => (v ? u.searchParams.set(k, v) : u.searchParams.delete(k));
    set("q", query.trim() || null);
    set("cluster", cluster !== null ? String(cluster) : null);
    set("color", colorBy !== "cluster" ? colorBy : null);
    const allMods = mods.size === presentMods.length;
    set("modality", allMods ? null : [...mods].join(","));
    window.history.replaceState(null, "", u.toString());
  }, [syncUrl, query, cluster, colorBy, mods, presentMods.length]);

  const visible = useMemo(() => {
    const allowed = new Set(presentMods.filter((m) => mods.has(m.key)).map((m) => m.i));
    const out: number[] = [];
    for (let i = 0; i < points.n; i++) {
      const y = points.year[i];
      if (y !== null && (y < years[0] || y > years[1])) continue;
      if (!allowed.has(points.modality[i])) continue;
      if (cluster !== null && points.cluster[i] !== cluster) continue;
      if (minScore > 0 && (points.score[i] ?? -1) < minScore) continue;
      out.push(i);
    }
    return out;
  }, [points, years, mods, presentMods, cluster, minScore]);

  const highlight = useMemo(() => (search ? new Set(search.ids) : null), [search]);
  const nHighlightVisible = useMemo(() => {
    if (!highlight) return 0;
    let n = 0;
    for (const i of visible) if (highlight.has(points.id[i])) n++;
    return n;
  }, [highlight, visible, points]);

  // legend counts on the visible set
  const counts = useMemo(() => {
    const byCluster = new Map<number, number>();
    const byMod = new Map<number, number>();
    for (const i of visible) {
      byCluster.set(points.cluster[i], (byCluster.get(points.cluster[i]) ?? 0) + 1);
      byMod.set(points.modality[i], (byMod.get(points.modality[i]) ?? 0) + 1);
    }
    return { byCluster, byMod };
  }, [visible, points]);

  const onHover = (i: number | null, x: number, y: number) => {
    if (i === null) {
      setHover(null);
      return;
    }
    setHover({ i, x, y });
    const id = points.id[i];
    if (titles[id] !== undefined) return;
    if (hoverTimer.current) clearTimeout(hoverTimer.current);
    hoverTimer.current = setTimeout(() => {
      getFamily(id)
        .then((f) => setTitles((t) => ({ ...t, [id]: f.title ?? "" })))
        .catch(() => setTitles((t) => ({ ...t, [id]: "" })));
    }, 160);
  };

  const toggleMod = (key: string) =>
    setMods((s) => {
      const n = new Set(s);
      if (n.has(key)) n.delete(key);
      else n.add(key);
      if (n.size === 0) return new Set(presentMods.map((m) => m.key));
      return n;
    });
  const onlyMod = (key: string) => setMods(new Set([key]));

  // label only clusters that are well represented in the current view
  const labelClusters = useMemo(() => {
    const min = Math.max(3, visible.length * 0.01);
    return clusters.filter((c) => (cluster === null || c.cluster_id === cluster) && (counts.byCluster.get(c.cluster_id) ?? 0) >= min);
  }, [clusters, cluster, counts, visible.length]);

  const clusterLegend = useMemo(
    () => clusters.filter((c) => c.cluster_id >= 0).sort((a, b) => b.size - a.size),
    [clusters],
  );

  const reset = () => {
    setYears([y0, y1]);
    setMods(new Set(presentMods.map((m) => m.key)));
    setMinScore(0);
    setCluster(null);
    setQuery("");
  };

  const tt = hover ? tooltipData(points, hover.i, clusterById) : null;

  return (
    <div className={`explorer${embedded ? " embedded" : ""}`}>
      <aside className="sidebar" aria-label="Map controls">
        {title && (
          <div>
            <h1>{title}</h1>
            {lede && <p className="lede">{lede}</p>}
          </div>
        )}

        <div className="field">
          <label className="field-label" htmlFor="map-search">
            <span>Search</span>
            {searching ? <span className="muted">searching…</span> : search ? <span>{fmtInt(search.total)} matches</span> : <span />}
          </label>
          <div className="input-wrap">
            <SearchIcon />
            <input
              id="map-search"
              className="input"
              placeholder="Target (HER2, TROP2…), assignee or drug code"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              autoComplete="off"
              spellCheck={false}
            />
            {query && (
              <button className="btn ghost small clear" onClick={() => setQuery("")} aria-label="Clear search">
                ✕
              </button>
            )}
          </div>
          {search && (
            <>
              <p className="tiny muted">
                {search.target ? (
                  <>
                    Target resolved to <b className="ink2">{search.target_label}</b> <span className="mono">({search.target})</span> ·{" "}
                  </>
                ) : null}
                {fmtInt(nHighlightVisible)} highlighted on the map
              </p>
              {search.results.length > 0 ? (
                <div className="results">
                  {search.results.slice(0, 6).map((r) => (
                    <Link key={r.family_id} className="result" href={`/patent/${encodeURIComponent(r.family_id)}`}>
                      <div className="r-title">{r.title}</div>
                      <div className="r-meta">
                        {r.assignee} · {r.year} · {modalityShort(r.modality)} · score {fmtPct(r.score)}
                      </div>
                    </Link>
                  ))}
                </div>
              ) : (
                <p className="small muted">No families match “{search.query}”.</p>
              )}
            </>
          )}
        </div>

        <div className="field">
          <div className="field-label">
            <span>Colour by</span>
            <span />
          </div>
          <div className="segmented" role="group" aria-label="Colour points by">
            {(["cluster", "modality", "score"] as ColorBy[])
              .filter((c) => c !== "score" || hasScore)
              .map((c) => (
                <button key={c} aria-pressed={colorBy === c} onClick={() => setColorBy(c)}>
                  {c === "score" ? "Dev. score" : c[0].toUpperCase() + c.slice(1)}
                </button>
              ))}
          </div>
        </div>

        <div className="field">
          <div className="field-label">
            <span>Priority year</span>
            <span className="num">
              {years[0]} – {years[1]}
            </span>
          </div>
          <YearRange min={y0} max={y1} value={years} onChange={setYears} />
        </div>

        {presentMods.length > 1 && (
          <div className="field">
            <div className="field-label">
              <span>Modality</span>
              <span className="small muted">click · double-click to isolate</span>
            </div>
            <div className="toggle-list">
              {presentMods.map((m) => (
                <button
                  key={m.key}
                  className="toggle"
                  aria-pressed={mods.has(m.key)}
                  onClick={() => toggleMod(m.key)}
                  onDoubleClick={() => onlyMod(m.key)}
                  title={points.dict.modality_label[m.i]}
                >
                  <span className="sw" style={{ background: modalityColor(m.key) }} />
                  {modalityShort(m.key)}
                  <span className="muted num">{fmtInt(counts.byMod.get(m.i) ?? 0)}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {hasScore && (
          <div className="field">
            <div className="field-label">
              <span>Minimum development score</span>
              <span className="num">{fmtPct(minScore)}</span>
            </div>
            <input
              className="single"
              type="range"
              min={0}
              max={0.9}
              step={0.05}
              value={minScore}
              onChange={(e) => setMinScore(Number(e.target.value))}
              aria-label="Minimum development score"
            />
          </div>
        )}

        <div className="field">
          <div className="field-label">
            <span>Legend</span>
            <span>
              <label className="small" style={{ display: "inline-flex", gap: 5, alignItems: "center", cursor: "pointer" }}>
                <input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} /> cluster labels
              </label>
            </span>
          </div>
          {colorBy === "cluster" && (
            <div className="legend">
              {cluster !== null && (
                <button className="btn small" style={{ alignSelf: "flex-start", marginBottom: 4 }} onClick={() => setCluster(null)}>
                  ← All clusters
                </button>
              )}
              {clusterLegend.map((c) => (
                <button
                  key={c.cluster_id}
                  className={`legend-row${cluster !== null && cluster !== c.cluster_id ? " off" : ""}`}
                  onClick={() => setCluster(cluster === c.cluster_id ? null : c.cluster_id)}
                  title="Show only this cluster"
                >
                  <span className="sw" style={{ background: clusterColor(c.cluster_id) }} />
                  <span>{c.label}</span>
                  <span className="n">{fmtInt(counts.byCluster.get(c.cluster_id) ?? 0)}</span>
                </button>
              ))}
              {(counts.byCluster.get(-1) ?? 0) > 0 && (
                <div className="legend-row">
                  <span className="sw" style={{ background: clusterColor(-1) }} />
                  <span>Unclustered</span>
                  <span className="n">{fmtInt(counts.byCluster.get(-1) ?? 0)}</span>
                </div>
              )}
            </div>
          )}
          {colorBy === "modality" && (
            <div className="legend">
              {presentMods.map((m) => (
                <button key={m.key} className={`legend-row${mods.has(m.key) ? "" : " off"}`} onClick={() => toggleMod(m.key)}>
                  <span className="sw" style={{ background: modalityColor(m.key) }} />
                  <span>{points.dict.modality_label[m.i]}</span>
                  <span className="n">{fmtInt(counts.byMod.get(m.i) ?? 0)}</span>
                </button>
              ))}
            </div>
          )}
          {colorBy === "score" && (
            <div>
              <div
                className="legend-gradient"
                style={{ background: `linear-gradient(90deg, ${[0, 0.17, 0.33, 0.5, 0.67, 0.83, 1].map((t) => rgbaCss(seqColor(t))).join(",")})` }}
              />
              <div className="legend-scale">
                <span>{fmtPct(scoreDomain[0])}</span>
                <span>{fmtPct((scoreDomain[0] + scoreDomain[1]) / 2)}</span>
                <span>≥ {fmtPct(scoreDomain[1])}</span>
              </div>
              <p className="tiny muted" style={{ marginTop: 6 }}>
                P(development signal within the label window). Grey: not scored.
              </p>
            </div>
          )}
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <button className="btn small" onClick={reset}>
            Reset filters
          </button>
          <span className="small muted">Drag to pan · scroll to zoom · click a point to open it</span>
        </div>
      </aside>

      <div ref={mapBoxRef} style={{ position: "relative", minHeight: 0 }}>
        <DeckMap
          points={points}
          visible={visible}
          highlight={highlight}
          colorBy={colorBy}
          scoreDomain={scoreDomain}
          clusters={labelClusters}
          showLabels={showLabels}
          scrollZoom={!embedded}
          onHover={onHover}
          onClick={(i) => onOpen(points.id[i])}
          onClusterClick={(id) => setCluster((c) => (c === id ? null : id))}
        />
        <div className="map-overlay tl">
          <div className="map-stat">
            <b>{fmtInt(visible.length)}</b> of {fmtInt(points.n)} families shown
            {cluster !== null && clusterById.get(cluster) && (
              <>
                {" "}
                · cluster <b>{clusterById.get(cluster)!.label}</b>{" "}
                <button className="btn ghost small" onClick={() => setCluster(null)} aria-label="Clear cluster filter">
                  ✕
                </button>
              </>
            )}
          </div>
        </div>
        {tt && hover && (
          <div
            className="tooltip"
            style={tooltipPos(hover.x, hover.y, mapBoxRef.current)}
          >
            <div className="tt-title">{titles[tt.id] ?? <span className="muted">Family {tt.id}</span>}</div>
            <dl>
              <dt>Family</dt>
              <dd className="mono">{tt.id}</dd>
              <dt>Assignee</dt>
              <dd>{tt.assignee}</dd>
              <dt>Priority</dt>
              <dd>{tt.year ?? "–"}</dd>
              <dt>Target</dt>
              <dd>{tt.target}</dd>
              <dt>Modality</dt>
              <dd>
                <span className="chip" style={{ padding: "0 7px" }}>
                  <span className="sw" style={{ background: modalityColor(tt.modality) }} />
                  {tt.modalityLabel}
                </span>
              </dd>
              <dt>Cluster</dt>
              <dd>{tt.cluster}</dd>
              {tt.score !== null && (
                <>
                  <dt>Dev. score</dt>
                  <dd>
                    <b>{fmtPct(tt.score)}</b>
                  </dd>
                </>
              )}
              {tt.tier !== null && (
                <>
                  <dt>Label</dt>
                  <dd>{TIER_TEXT[tt.tier] ?? tt.tier}</dd>
                </>
              )}
            </dl>
            <div className="tt-foot">Click to open the patent page</div>
          </div>
        )}
      </div>
    </div>
  );
}

function tooltipData(p: Points, i: number, clusters: Map<number, Cluster>) {
  const t = p.target[i];
  const m = p.dict.modality[p.modality[i]];
  return {
    id: p.id[i],
    assignee: p.dict.assignee[p.assignee[i]] ?? "–",
    year: p.year[i],
    target: t >= 0 ? `${p.dict.target_label[t]}${p.dict.target_label[t] !== p.dict.target[t] ? ` (${p.dict.target[t]})` : ""}` : "–",
    modality: m,
    modalityLabel: p.dict.modality_label[p.modality[i]] ?? m,
    cluster: p.cluster[i] < 0 ? "Unclustered" : clusters.get(p.cluster[i])?.label ?? `Cluster ${p.cluster[i]}`,
    score: p.score[i],
    tier: p.tier[i],
  };
}

function tooltipPos(x: number, y: number, box: HTMLDivElement | null): React.CSSProperties {
  const w = box?.clientWidth ?? 1000;
  const h = box?.clientHeight ?? 700;
  const tw = 300;
  const th = 230;
  return {
    left: x + 16 + tw > w ? Math.max(8, x - tw - 16) : x + 16,
    top: Math.max(8, Math.min(y - 20, h - th - 8)),
  };
}

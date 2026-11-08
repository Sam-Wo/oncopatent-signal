"use client";

import { useMemo, useState } from "react";
import { useWidth } from "@/lib/useWidth";
import { CATEGORICAL, rgbaCss, seqColor, SHAP_DOWN, SHAP_UP } from "@/lib/colors";
import { fmtInt, fmtPct, fmtSigned, niceTicks, niceTicksCover, sigmoid } from "@/lib/format";
import type { ShapContribution } from "@/lib/types";

// ------------------------------------------------------------------------------------------------
// SHAP waterfall (log-odds space, probability tick labels)
// ------------------------------------------------------------------------------------------------

const P_TICKS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99];
const logit = (p: number) => Math.log(p / (1 - p));

export function ShapWaterfall({
  base,
  contributions,
  other,
  final,
}: {
  base: number;
  contributions: ShapContribution[];
  other: { n: number; shap: number } | null;
  final: number;
}) {
  const rows = useMemo(() => {
    const r: { label: string; detail?: string; shap: number; start: number; end: number }[] = [];
    let cur = base;
    for (const c of contributions) {
      r.push({ label: c.label, detail: c.value !== null ? fmtValue(c.value) : undefined, shap: c.shap, start: cur, end: cur + c.shap });
      cur += c.shap;
    }
    if (other && other.n > 0) {
      r.push({ label: `${other.n} other feature${other.n > 1 ? "s" : ""}`, shap: other.shap, start: cur, end: cur + other.shap });
      cur += other.shap;
    }
    return r;
  }, [base, contributions, other]);

  const [ref, W] = useWidth();
  const labelW = Math.min(250, Math.round(W * 0.42));
  const valW = 56;
  const rowH = 26;
  const top = 34;
  const H = top + (rows.length + 2) * rowH + 8;
  const xs = [base, final, ...rows.flatMap((r) => [r.start, r.end])];
  let lo = Math.min(...xs);
  let hi = Math.max(...xs);
  const pad = Math.max(0.15, (hi - lo) * 0.08);
  lo -= pad;
  hi += pad;
  const x = (v: number) => labelW + ((v - lo) / (hi - lo)) * (W - labelW - valW);
  // keep ticks at least ~56px apart
  const shownTicks: number[] = [];
  for (const p of P_TICKS) {
    if (logit(p) < lo || logit(p) > hi) continue;
    const last = shownTicks[shownTicks.length - 1];
    if (last === undefined || x(logit(p)) - x(logit(last)) >= 56) shownTicks.push(p);
  }

  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="SHAP explanation of the development score">
        <g className="axis">
          {shownTicks.map((p) => (
            <g key={p}>
              <line x1={x(logit(p))} x2={x(logit(p))} y1={top - 6} y2={H - 6} stroke="var(--grid)" />
              <text x={x(logit(p))} y={top - 12} textAnchor="middle">
                {fmtPct(p, p < 0.1 && p * 100 !== Math.round(p * 100) ? 1 : 0)}
              </text>
            </g>
          ))}
          <text x={labelW - 10} y={top - 12} textAnchor="end">
            P(development) →
          </text>
        </g>
        {/* base */}
        <Row y={top} x={labelW - 10} label="Average family (base value)" labelStrong>
          <line x1={x(base)} x2={x(base)} y1={top + 4} y2={top + rowH - 4} stroke="var(--ink-2)" strokeWidth={2} />
          <text x={W - 4} y={top + rowH / 2 + 4} textAnchor="end" className="num">
            {fmtPct(sigmoid(base))}
          </text>
        </Row>
        {rows.map((r, i) => {
          const y = top + (i + 1) * rowH;
          const x0 = x(Math.min(r.start, r.end));
          const x1 = x(Math.max(r.start, r.end));
          const up = r.shap >= 0;
          return (
            <g key={i}>
              <title>{`${r.label}${r.detail ? ` = ${r.detail}` : ""}: ${fmtSigned(r.shap, 3)} log-odds`}</title>
              <rect x={0} y={y} width={W} height={rowH} fill="transparent" />
              <text x={labelW - 10} y={y + rowH / 2 + 4} textAnchor="end">
                <tspan fill="var(--ink)">{truncate(r.label, Math.max(14, Math.floor((labelW - 60) / 6.3)))}</tspan>
                {r.detail !== undefined && <tspan fill="var(--muted)">{` = ${r.detail}`}</tspan>}
              </text>
              <rect x={x0} y={y + 6} width={Math.max(2, x1 - x0)} height={rowH - 12} rx={3} fill={up ? SHAP_UP : SHAP_DOWN} />
              {i < rows.length && (
                <line x1={x(r.end)} x2={x(r.end)} y1={y + rowH - 6} y2={y + rowH + 6} stroke="var(--border-strong)" />
              )}
              <text x={W - 4} y={y + rowH / 2 + 4} textAnchor="end" className="num" fill={up ? "#9b2c25" : "#1d4f8f"}>
                {fmtSigned(r.shap, 2)}
              </text>
            </g>
          );
        })}
        <Row y={top + (rows.length + 1) * rowH} x={labelW - 10} label="This family" labelStrong>
          <circle cx={x(final)} cy={top + (rows.length + 1) * rowH + rowH / 2} r={5.5} fill="var(--ink)" stroke="#fff" strokeWidth={2} />
          <text x={W - 4} y={top + (rows.length + 1) * rowH + rowH / 2 + 4} textAnchor="end" className="label-strong num">
            {fmtPct(sigmoid(final))}
          </text>
        </Row>
      </svg>
      <div style={{ display: "flex", gap: "4px 16px", marginTop: 6, flexWrap: "wrap" }} className="small muted">
        <span>
          <span className="score-dot" style={{ display: "inline-block", background: SHAP_UP, marginRight: 5 }} />
          raises likelihood
        </span>
        <span>
          <span className="score-dot" style={{ display: "inline-block", background: SHAP_DOWN, marginRight: 5 }} />
          lowers likelihood
        </span>
        <span style={{ marginLeft: "auto" }}>values in log-odds; axis labelled in probability</span>
      </div>
    </div>
  );
}

function Row({ x, y, label, labelStrong, children }: { x: number; y: number; label: string; labelStrong?: boolean; children: React.ReactNode }) {
  return (
    <g>
      <text x={x} y={y + 26 / 2 + 4} textAnchor="end" className={labelStrong ? "label-strong" : undefined}>
        {label}
      </text>
      {children}
    </g>
  );
}

function truncate(s: string, n: number) {
  return s.length > n ? `${s.slice(0, n - 1)}…` : s;
}

function fmtValue(v: number) {
  if (Number.isInteger(v)) return String(v);
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

// ------------------------------------------------------------------------------------------------
// Sparkline (yearly counts, recent window shaded)
// ------------------------------------------------------------------------------------------------

export function Sparkline({
  data,
  years,
  recentFrom,
  width = 160,
  height = 36,
  color = "var(--accent)",
  fluid = false,
}: {
  data: [number, number][];
  years?: [number, number] | null;
  recentFrom?: number | null;
  width?: number;
  height?: number;
  color?: string;
  /** stretch horizontally to the container (width becomes the drawing resolution) */
  fluid?: boolean;
}) {
  const map = new Map(data);
  const y0 = years?.[0] ?? (data.length ? data[0][0] : 0);
  const y1 = years?.[1] ?? (data.length ? data[data.length - 1][0] : 0);
  const series: [number, number][] = [];
  for (let y = y0; y <= y1; y++) series.push([y, map.get(y) ?? 0]);
  const max = Math.max(1, ...series.map((d) => d[1]));
  const px = (y: number) => 2 + ((y - y0) / Math.max(1, y1 - y0)) * (width - 6);
  const py = (n: number) => height - 3 - (n / max) * (height - 8);
  const line = series.map(([y, n], i) => `${i ? "L" : "M"}${px(y).toFixed(1)},${py(n).toFixed(1)}`).join("");
  const area = `${line}L${px(y1).toFixed(1)},${height - 3}L${px(y0).toFixed(1)},${height - 3}Z`;
  const last = series[series.length - 1];
  const peak = series.reduce((a, b) => (b[1] > a[1] ? b : a), series[0] ?? [0, 0]);
  return (
    <svg className="spark" width={fluid ? "100%" : width} height={height} viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio={fluid ? "none" : undefined} role="img"
      aria-label={`Filings per year ${y0}–${y1}, peak ${peak[1]} in ${peak[0]}`}>
      <title>{series.map(([y, n]) => `${y}: ${n}`).join("\n")}</title>
      {recentFrom && recentFrom <= y1 && (
        <rect x={px(Math.max(recentFrom, y0)) - 2} y={0} width={px(y1) - px(Math.max(recentFrom, y0)) + 4} height={height} fill="var(--surface-3)" rx={3} />
      )}
      <line x1={2} x2={width - 4} y1={height - 3} y2={height - 3} stroke="var(--border-strong)" />
      <path d={area} fill={color} opacity={0.1} />
      <path d={line} fill="none" stroke={color} strokeWidth={1.75} strokeLinejoin="round" strokeLinecap="round" />
      {last && <circle cx={px(last[0])} cy={py(last[1])} r={2.8} fill={color} stroke="#fff" strokeWidth={1.2} />}
    </svg>
  );
}

// ------------------------------------------------------------------------------------------------
// Bar list (horizontal bars with labels)
// ------------------------------------------------------------------------------------------------

export function BarList({
  rows,
  format = fmtInt,
  color = "var(--accent)",
}: {
  rows: { label: React.ReactNode; value: number; title?: string; color?: string }[];
  format?: (n: number) => string;
  color?: string;
}) {
  const max = Math.max(1e-9, ...rows.map((r) => r.value));
  return (
    <div className="barlist">
      {rows.map((r, i) => (
        <div key={i} className="barlist-row" title={r.title}>
          <span className="bl-label">{r.label}</span>
          <span className="bl-track">
            <span className="bl-bar" style={{ display: "block", width: `${Math.max(1.5, (r.value / max) * 100)}%`, background: r.color ?? color }} />
          </span>
          <span className="bl-val">{format(r.value)}</span>
        </div>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------
// Heatmap (HTML table; sequential blue)
// ------------------------------------------------------------------------------------------------

export function Heatmap({
  rows,
  cols,
  colLabels,
  values,
  rowTitle,
  colTitle,
}: {
  rows: string[];
  cols: string[];
  colLabels?: string[];
  values: number[][];
  rowTitle: string;
  colTitle: string;
}) {
  const max = Math.max(1, ...values.flat());
  return (
    <div className="table-wrap">
      <table className="heatmap" aria-label={`${rowTitle} by ${colTitle}`}>
        <thead>
          <tr>
            <th className="row muted tiny" style={{ textTransform: "uppercase", letterSpacing: ".05em" }}>
              {rowTitle} ↓ · {colTitle} →
            </th>
            {cols.map((c, j) => (
              <th key={c} title={c}>
                {colLabels?.[j] ?? c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r}>
              <th className="row">{r}</th>
              {cols.map((c, j) => {
                const v = values[i]?.[j] ?? 0;
                const t = v / max;
                const bg = v === 0 ? "var(--surface-2)" : rgbaCss(seqColor(0.08 + t * 0.92));
                return (
                  <td key={c} style={{ background: bg, color: t > 0.55 ? "#fff" : "var(--ink)" }} title={`${r} × ${colLabels?.[j] ?? c}: ${v}`}>
                    {v || ""}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------
// Stacked columns (counts per year by category)
// ------------------------------------------------------------------------------------------------

export function StackedColumns({
  data,
  keys,
}: {
  data: { year: number; values: Record<string, number> }[];
  keys: string[];
}) {
  const [hover, setHover] = useState<number | null>(null);
  const [ref, W] = useWidth();
  const H = 240;
  const m = { l: 34, r: 8, t: 10, b: 24 };
  const totals = data.map((d) => keys.reduce((s, k) => s + (d.values[k] ?? 0), 0));
  const max = Math.max(1, ...totals);
  const ticks = niceTicksCover(0, max, 4);
  const yMax = Math.max(max, ticks[ticks.length - 1] ?? max);
  const bw = (W - m.l - m.r) / Math.max(1, data.length);
  const barW = Math.min(22, bw - 3);
  const y = (v: number) => H - m.b - (v / yMax) * (H - m.t - m.b);
  const colorOf = (k: string, i: number) => (k === "Other" ? "#b8b9bd" : CATEGORICAL[i % CATEGORICAL.length]);
  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="ADC filings per priority year by payload">
        <g className="grid">
          {ticks.map((t) => (
            <line key={t} x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />
          ))}
        </g>
        <g className="axis">
          {ticks.map((t) => (
            <text key={t} x={m.l - 6} y={y(t) + 4} textAnchor="end">
              {t}
            </text>
          ))}
          {data.map((d, i) =>
            i % Math.ceil(data.length / Math.max(3, Math.floor(W / 70))) === 0 ? (
              <text key={d.year} x={m.l + i * bw + bw / 2} y={H - 6} textAnchor="middle">
                {d.year}
              </text>
            ) : null,
          )}
        </g>
        {data.map((d, i) => {
          let acc = 0;
          const cx = m.l + i * bw + (bw - barW) / 2;
          const segs = keys.map((k, ki) => {
            const v = d.values[k] ?? 0;
            const y1 = y(acc);
            acc += v;
            const y2 = y(acc);
            return v > 0 ? (
              <rect key={k} x={cx} y={y2} width={barW} height={Math.max(0, y1 - y2 - (acc < totals[i] ? 0 : 0))} fill={colorOf(k, ki)}
                stroke="var(--surface)" strokeWidth={1} />
            ) : null;
          });
          return (
            <g key={d.year} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} opacity={hover === null || hover === i ? 1 : 0.55}>
              <rect x={m.l + i * bw} y={m.t} width={bw} height={H - m.t - m.b} fill="transparent" />
              {segs}
            </g>
          );
        })}
        <line className="baseline" x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} />
      </svg>
      {hover !== null && data[hover] && (
        <div className="chart-tip" style={{ left: `${((m.l + hover * bw + bw / 2) / W) * 100}%`, top: 4, transform: "translateX(-50%)" }}>
          <b>{data[hover].year}</b> · {totals[hover]} ADC families
          {keys
            .filter((k) => (data[hover].values[k] ?? 0) > 0)
            .map((k) => (
              <div key={k} className="small" style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <span className="score-dot" style={{ background: colorOf(k, keys.indexOf(k)) }} />
                <span>{k}</span>
                <span className="num" style={{ marginLeft: "auto" }}>
                  {data[hover].values[k]}
                </span>
              </div>
            ))}
        </div>
      )}
      <div className="chips" style={{ marginTop: 8 }}>
        {keys.map((k, i) => (
          <span key={k} className="chip">
            <span className="sw" style={{ background: colorOf(k, i) }} />
            {k}
          </span>
        ))}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------
// Scatter (white space: patent growth vs literature growth)
// ------------------------------------------------------------------------------------------------

export interface ScatterPoint {
  key: string;
  x: number;
  y: number;
  r: number;
  color: string;
  label: string;
  tip: React.ReactNode;
  emphasis?: boolean;
}

export function GrowthScatter({
  points,
  xLabel,
  yLabel,
  onSelect,
  selected,
}: {
  points: ScatterPoint[];
  xLabel: string;
  yLabel: string;
  onSelect?: (key: string) => void;
  selected?: string | null;
}) {
  const [hover, setHover] = useState<ScatterPoint | null>(null);
  const [ref, W] = useWidth(720);
  const H = Math.round(Math.min(480, Math.max(300, W * 0.55)));
  const m = { l: 56, r: 18, t: 16, b: 44 };
  const clip = (v: number) => Math.max(-1, Math.min(4, v));
  const xs = points.map((p) => clip(p.x));
  const ys = points.map((p) => clip(p.y));
  const lo = Math.min(-0.5, ...xs, ...ys);
  const hiX = Math.max(1, ...xs) * 1.06 + 0.05;
  const hiY = Math.max(1, ...ys) * 1.08 + 0.08;
  const sx = (v: number) => m.l + ((clip(v) - lo) / (hiX - lo)) * (W - m.l - m.r);
  const sy = (v: number) => H - m.b - ((clip(v) - lo) / (hiY - lo)) * (H - m.t - m.b);
  const xt = niceTicks(lo, hiX, 6);
  const yt = niceTicks(lo, hiY, 6);
  const diagEnd = Math.min(hiX, hiY);
  const labelled = [...points].filter((p) => p.emphasis).slice(0, 8);
  return (
    <div className="chart" ref={ref}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} versus ${xLabel}`}>
        {/* white-space region: literature outgrowing patents */}
        <path
          d={`M${sx(lo)},${sy(lo)} L${sx(diagEnd)},${sy(diagEnd)} L${sx(lo)},${sy(diagEnd)} Z`}
          fill="var(--accent-soft)"
          opacity={0.55}
        />
        <g className="grid">
          {xt.map((t) => (
            <line key={`x${t}`} x1={sx(t)} x2={sx(t)} y1={m.t} y2={H - m.b} />
          ))}
          {yt.map((t) => (
            <line key={`y${t}`} x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} />
          ))}
        </g>
        <line x1={sx(0)} x2={sx(0)} y1={m.t} y2={H - m.b} stroke="var(--border-strong)" />
        <line x1={m.l} x2={W - m.r} y1={sy(0)} y2={sy(0)} stroke="var(--border-strong)" />
        <line x1={sx(lo)} y1={sy(lo)} x2={sx(diagEnd)} y2={sy(diagEnd)} stroke="var(--muted)" strokeWidth={1} />
        <text x={sx(diagEnd) - 4} y={sy(diagEnd) + 14} textAnchor="end" className="tiny" fill="var(--muted)">
          equal growth
        </text>
        <text x={m.l + 8} y={m.t + 14} fill="var(--accent-ink)" style={{ fontWeight: 600 }}>
          White space ↖ literature outpacing patents
        </text>
        <g className="axis">
          {xt.map((t) => (
            <text key={`xl${t}`} x={sx(t)} y={H - m.b + 16} textAnchor="middle">
              {fmtSignedPctShort(t)}
            </text>
          ))}
          {yt.map((t) => (
            <text key={`yl${t}`} x={m.l - 8} y={sy(t) + 4} textAnchor="end">
              {fmtSignedPctShort(t)}
            </text>
          ))}
          <text x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle" style={{ fill: "var(--ink-2)" }}>
            {xLabel}
          </text>
          <text transform={`translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle" style={{ fill: "var(--ink-2)" }}>
            {yLabel}
          </text>
        </g>
        {points.map((p) => (
          <circle
            key={p.key}
            cx={sx(p.x)}
            cy={sy(p.y)}
            r={p.r}
            fill={p.color}
            fillOpacity={selected && selected !== p.key ? 0.25 : 0.78}
            stroke={selected === p.key ? "var(--ink)" : "#fff"}
            strokeWidth={selected === p.key ? 2 : 1.5}
            style={{ cursor: onSelect ? "pointer" : "default" }}
            onMouseEnter={() => setHover(p)}
            onMouseLeave={() => setHover(null)}
            onClick={() => onSelect?.(p.key)}
          />
        ))}
        {labelled.map((p) => (
          <text key={`l${p.key}`} x={sx(p.x) + p.r + 4} y={sy(p.y) + 4} className="label-strong" style={{ fontSize: 11.5, pointerEvents: "none" }}>
            {p.label}
          </text>
        ))}
      </svg>
      {hover && (
        <div
          className="chart-tip"
          style={{
            left: `${(sx(hover.x) / W) * 100}%`,
            top: `${(sy(hover.y) / H) * 100}%`,
            transform: sx(hover.x) > W * 0.65 ? "translate(calc(-100% - 12px), -50%)" : "translate(12px, -50%)",
          }}
        >
          {hover.tip}
        </div>
      )}
    </div>
  );
}

function fmtSignedPctShort(v: number) {
  const s = `${Math.round(v * 100)}%`;
  return v > 0 ? `+${s}` : s;
}



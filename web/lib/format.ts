export const fmtInt = (n: number | null | undefined) => (n === null || n === undefined ? "–" : n.toLocaleString("en-US"));

export function fmtCompact(n: number | null | undefined): string {
  if (n === null || n === undefined) return "–";
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(1).replace(/\.0$/, "")}M`;
  if (Math.abs(n) >= 1e4) return `${(n / 1e3).toFixed(0)}K`;
  return n.toLocaleString("en-US");
}

export const fmtPct = (p: number | null | undefined, digits = 0) =>
  p === null || p === undefined ? "–" : `${(p * 100).toFixed(digits)}%`;

export function fmtSignedPct(p: number | null | undefined, digits = 0): string {
  if (p === null || p === undefined) return "–";
  const v = (p * 100).toFixed(digits);
  return p > 0 ? `+${v}%` : `${v}%`;
}

export const fmtNum = (n: number | null | undefined, digits = 2) =>
  n === null || n === undefined ? "–" : n.toFixed(digits);

export function fmtSigned(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined) return "–";
  const s = Math.abs(n).toFixed(digits);
  return n >= 0 ? `+${s}` : `−${s}`;
}

export function fmtDate(d: string | null | undefined): string {
  if (!d) return "–";
  const dt = new Date(`${d}T00:00:00Z`);
  if (Number.isNaN(dt.getTime())) return d;
  return dt.toLocaleDateString("en-GB", { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
}

export const humanize = (s: string | null | undefined) =>
  s ? s.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase()) : "–";

export const MODALITY_SHORT: Record<string, string> = {
  small_molecule: "Small molecule",
  mab: "mAb",
  adc: "ADC",
  bispecific: "Bispecific",
  car_t: "CAR-T",
  cell_therapy: "Cell therapy",
  vaccine: "Vaccine",
  rna: "RNA",
  radioligand: "Radioligand",
  other: "Other",
  unknown: "Unknown",
};

export const modalityShort = (m: string | null | undefined) => (m ? MODALITY_SHORT[m] ?? humanize(m) : "–");

export const TIER_TEXT: Record<number, string> = {
  2: "Tier 2 · trial in window",
  1: "Tier 1 · SEC / press only",
  0: "Tier 0 · no signal",
};

export function sigmoid(x: number) {
  return 1 / (1 + Math.exp(-x));
}

/** "nice" tick values for a linear axis */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!(max > min)) return [min];
  const span = max - min;
  const step0 = span / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

/** like niceTicks but the last tick is >= max (axis covers the data) */
export function niceTicksCover(min: number, max: number, count = 5): number[] {
  const t = niceTicks(min, max, count);
  if (t.length >= 2 && t[t.length - 1] < max) t.push(Number((t[t.length - 1] + (t[1] - t[0])).toFixed(10)));
  return t;
}
